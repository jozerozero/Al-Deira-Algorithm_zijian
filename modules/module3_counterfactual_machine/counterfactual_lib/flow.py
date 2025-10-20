import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.module3_counterfactual_machine.counterfactual_lib.utils import weights_init
from modules.module3_counterfactual_machine.counterfactual_lib.networks import LinearBlock

# ---------- 小工具 ----------
def make_mlp(in_dim, out_dim, hidden_dim, n_layers, norm='none', activ='elu'):
    # layers = [LinearBlock(in_dim, hidden_dim, norm, activ)]
    layers = []
    # for _ in range(max(0, n_layers - 2)):
    #     layers.append(LinearBlock(hidden_dim, hidden_dim, norm, activ))
    # layers.append(LinearBlock(in_dim, hidden_dim, 'none', 'none'))
    layers.append(LinearBlock(in_dim, out_dim, 'none', 'none'))
    return nn.Sequential(*layers)

# ---------- 改进版 RQS：定义域/值域固定在 [0,1] ----------
def rational_quadratic_spline_1d(
    x,
    widths, heights, derivatives,
    inverse=False,
    min_derivative=1e-3,
    # 每个 bin 至少占总区间的 frac/K
    min_bin_width_frac=0.08,
    min_bin_height_frac=0.1,
):
    """
    单调分段有理二次样条，域和值域均为 [0,1]。
    x:            (B, 1),  forward: x∈[0,1] -> y∈[0,1];  inverse: y∈[0,1] -> x∈[0,1]
    widths:       (B, K)  -> softmax 后分配到 [0,1]
    heights:      (B, K)  -> softmax 后分配到 [0,1]
    derivatives:  (B, K+1)-> softplus 后 >= 0
    """
    B, _ = x.shape
    K = widths.shape[1]
    # K = 1

    # 区间固定为 [0,1]
    left = 0.0
    right = 1.0
    bottom = 0.0
    top = 1.0

    # 相对最小 bin 宽/高
    total_w = right - left  # =1
    total_h = top - bottom  # =1
    min_bin_width = total_w * (min_bin_width_frac / K)
    min_bin_height = total_h * (min_bin_height_frac / K)

    # 归一化并拉伸到真实区间 [0,1]
    widths = F.softmax(widths, dim=-1)
    widths = widths * (total_w - K * min_bin_width) + min_bin_width
    cumwidths = torch.cumsum(widths, dim=-1)                       # (B, K)
    cumwidths = F.pad(cumwidths, (1, 0), value=0.0)                # (B, K+1)
    xk = left + cumwidths                                          # (B, K+1) in [0,1]
    wk = xk[:, 1:] - xk[:, :-1]                                    # (B, K)

    heights = F.softmax(heights, dim=-1)
    heights = heights * (total_h - K * min_bin_height) + min_bin_height
    cumheights = torch.cumsum(heights, dim=-1)                     # (B, K)
    cumheights = F.pad(cumheights, (1, 0), value=0.0)              # (B, K+1)
    yk = bottom + cumheights                                       # (B, K+1) in [0,1]
    hk = yk[:, 1:] - yk[:, :-1]                                    # (B, K)

    derivatives = F.softplus(derivatives) + min_derivative         # (B, K+1)
    dk = derivatives[:, :-1]                                       # (B, K)
    dk1 = derivatives[:, 1:]                                       # (B, K)

    # 强制输入在 [0,1] 内（避免 tails 逻辑）
    xin = x.clamp(0.0, 1.0)

    # 找 bin（向量化）
    x_exp = xin.expand_as(xk)                                      # (B, K+1)
    left_mask = (x_exp >= xk)
    bin_idx = left_mask[:, :-1].sum(dim=-1, keepdim=True) - 1      # (B, 1)
    bin_idx = bin_idx.clamp(min=0, max=K-1)

    gather = lambda t: torch.gather(t, 1, bin_idx)
    xk_l = gather(xk[:, :-1])                                      # (B,1)
    xk_r = gather(xk[:, 1:])
    yk_l = gather(yk[:, :-1])
    wk_l = gather(wk)
    hk_l = gather(hk)
    dk_l = gather(dk)
    dk_r = gather(dk1)

    if not inverse:
        # forward: x -> y
        t = (xin - xk_l) / (wk_l + 1e-12)                          # ∈[0,1]
        r = hk_l / (wk_l + 1e-12)

        t1mt = t * (1 - t)
        num = r * t * t + dk_l * t1mt
        den = r + (dk_r + dk_l - 2 * r) * t1mt
        y_in = yk_l + hk_l * (num / (den + 1e-12))

        # 结果限定 [0,1]
        return y_in.clamp(0.0, 1.0)
    else:
        # inverse: y -> x
        s = (xin - yk_l) / (hk_l + 1e-12)
        r = hk_l / (wk_l + 1e-12)

        # 解二次式
        a = r
        A = (a - s * (dk_r + dk_l - 2 * a))
        Bc = (s * (dk_r + dk_l) - dk_l)
        C = -s

        discriminant = Bc * Bc - 4 * A * C
        discriminant = discriminant.clamp(min=1e-12)
        sqrt_disc = torch.sqrt(discriminant)

        # A≈0 用线性解，数值更稳
        epsA = 1e-10
        is_linear = (A.abs() < epsA)
        t_lin = (-C) / (Bc + 1e-12)

        t1 = (-Bc + sqrt_disc) / (2 * A + 1e-12)
        t2 = (-Bc - sqrt_disc) / (2 * A + 1e-12)

        valid1 = (t1 >= 0) & (t1 <= 1)
        valid2 = (t2 >= 0) & (t2 <= 1)
        t_mid = torch.where((t1 - 0.5).abs() <= (t2 - 0.5).abs(), t1, t2)
        t_quad = torch.where(valid1 & ~valid2, t1,
                     torch.where(~valid1 & valid2, t2, t_mid))

        t_candidate = torch.where(is_linear, t_lin, t_quad).clamp(0.0, 1.0)
        x_invert = xk_l + wk_l * t_candidate

        # 结果限定 [0,1]
        return x_invert.clamp(0.0, 1.0)

# ---------- 条件 RQS（域/值域均为 [0,1]，无 sigmoid/logit） ----------
class ConditionalRQS1D(nn.Module):
    """
    y = RQS(x; cond),  x,y ∈ [0,1];  inverse: x = RQS^{-1}(y; cond)
    """
    def __init__(self, cond_dim, K=8, hidden_dim=128, n_layers=3,
                 norm='none', activ='elu', init_type='half'):
        super().__init__()
        self.K = K
        self.param_net = make_mlp(cond_dim, 3*K + 1, hidden_dim, n_layers, norm, activ)
        self.apply(weights_init("half"))
        # print("weights_init")
        # exit()

    def _params(self, cond):
        raw = self.param_net(cond)                  # (B, 3K+1)
        widths = raw[:, :self.K]
        heights = raw[:, self.K:2*self.K]
        derivatives = raw[:, 2*self.K:]             # (B, K+1)
        return widths, heights, derivatives

    def forward(self, x, cond):
        widths, heights, derivatives = self._params(cond)
        # 输入 x 已假定在 [0,1]；若有少量越界，内部会 clamp
        return rational_quadratic_spline_1d(
            x, widths, heights, derivatives, inverse=False
        )

    def inverse(self, y, cond, eps=1e-6):
        # y 也在 [0,1]；为稳妥可轻微裁剪
        y = y.clamp(eps, 1.0 - eps)
        widths, heights, derivatives = self._params(cond)
        return rational_quadratic_spline_1d(
            y, widths, heights, derivatives, inverse=True
        )

# ---------- 外层封装 ----------
class ContinuousTreatmentParentFlowNet1D(nn.Module):
    """
    forward(covariate, treatment, tau) -> target  (一维, ∈[0,1])
    inverse(covariate, target,   tau) -> treatment(一维, ∈[0,1])
    """
    def __init__(self, model_config, data_config):
        super().__init__()
        assert data_config.treatment_dim == 1 and data_config.target_dim == 1, \
            "This 1D flow requires treatment_dim == target_dim == 1"

        cov_dim = data_config.covariate_dim
        tau_dim = getattr(model_config, 'tau_dim', 1)

        self.cov_proj = make_mlp(
            cov_dim, model_config.hidden_dim,
            model_config.hidden_dim, max(2, model_config.n_layers//2),
            model_config.norm, model_config.activ
        )
        self.tau_proj = make_mlp(
            tau_dim, model_config.tau_embed_dim,
            model_config.hidden_dim//2, max(2, model_config.n_layers//2),
            model_config.norm, model_config.activ
        )

        cond_dim = model_config.hidden_dim + model_config.tau_embed_dim

        self.flow = ConditionalRQS1D(
            cond_dim=cond_dim,
            K=getattr(model_config, 'rqs_bins', 8),
            hidden_dim=model_config.hidden_dim,
            n_layers=model_config.n_layers,
            norm=model_config.norm,
            activ=model_config.activ,
            init_type=model_config.init_type,
        )

    def _cond(self, covariate, tau):
        h_cov = self.cov_proj(covariate)
        h_tau = self.tau_proj(tau)
        return torch.cat([h_cov, h_tau], dim=1)

    def forward(self, covariate, treatment, tau):
        cond = self._cond(covariate, tau)
        # 假定 treatment ∈ [0,1]；为了稳妥可以 clamp
        treatment = treatment.clamp(0.0, 1.0)
        y = self.flow(treatment, cond)           # y ∈ [0,1]
        return y

    @torch.no_grad()
    def inverse(self, covariate, target, tau):
        cond = self._cond(covariate, tau)
        target = target.clamp(0.0, 1.0)
        x = self.flow.inverse(target, cond)      # x ∈ [0,1]
        return x


class LinearSigmoidFlowNet1D(nn.Module):
    """
    forward(covariate, treatment, tau) -> target (y in [0,1])
    inverse(covariate, target,   tau) -> treatment (x in [0,1], 可选裁剪)

    形式： y = sigmoid([cov, treat, tau] @ W + b)
    其中 W 形状为 ((cov_dim + 1 + tau_dim), 1)
    """
    def __init__(self, model_config, data_config, clamp_inputs=True, clamp_outputs=True, eps=1e-6):
        super().__init__()
        assert data_config.treatment_dim == 1 and data_config.target_dim == 1, \
            "This 1D linear-sigmoid flow requires treatment_dim == target_dim == 1"

        self.cov_dim = data_config.covariate_dim
        self.tau_dim = getattr(model_config, 'tau_dim', 1)
        self.D = self.cov_dim + 1 + self.tau_dim

        # 学习参数
        self.weight = nn.Parameter(torch.ones(self.D, 1) * -1.3)
        self.bias   = nn.Parameter(torch.ones(1) * 1.9)

        # 初始化：如果你在外部定义了 init_type='half'，则所有参数置 0.5
        init_type = getattr(model_config, 'init_type', 'default')
        if init_type == 'half':
            with torch.no_grad():
                self.weight.fill_(1.0)
                self.bias.fill_(1.0)

        self.clamp_inputs  = clamp_inputs   # 是否把 treatment/target 裁剪到 [0,1]
        self.clamp_outputs = clamp_outputs  # 是否把网络输出裁剪到 [0,1]
        self.eps = eps

    def _concat(self, covariate, treatment, tau):
        """
        拼接 [cov, treat, tau] -> (B, D)
        covariate: (B, cov_dim)
        treatment: (B, 1)
        tau:       (B, tau_dim)
        """
        if self.clamp_inputs:
            treatment = treatment.clamp(0.0, 1.0)
        return torch.cat([covariate, treatment, tau], dim=1)  # (B, D)

    def forward(self, covariate, treatment, tau):
        z = self._concat(covariate, treatment, tau)           # (B, D)
        logits = z @ self.weight + self.bias                  # (B, 1)
        y = torch.sigmoid(logits)                             # (B, 1)
        if self.clamp_outputs:
            y = y.clamp(self.eps, 1.0 - self.eps)
        return y

    @torch.no_grad()
    def inverse(self, covariate, target, tau):
        """
        解析逆：在给定 (covariate, tau, target) 时解出 treatment。
        target 需在 (0,1) 内；数值上做轻微裁剪后取 logit。
        若 w_t 过小会导致数值不稳定，这里做了一个安全下界。
        """
        # 取出权重分块
        wc = self.weight[:self.cov_dim, 0]                    # (cov_dim,)
        wt = self.weight[self.cov_dim, 0]                     # scalar (treatment 的系数)
        wτ = self.weight[self.cov_dim+1:, 0]                  # (tau_dim,)

        # 安全的 logit
        y = target
        if self.clamp_inputs:
            y = y.clamp(self.eps, 1.0 - self.eps)
        logit_y = torch.logit(y, eps=self.eps)                # (B,1)

        # 计算偏置项与 cov/tau 贡献
        base = (covariate @ wc.view(-1, 1)) + (tau @ wτ.view(-1, 1)) + self.bias  # (B,1)

        # 处理 w_t 过小（接近 0）导致的不稳定：给一个符号保持的安全下界
        # 若 wt == 0，选择一个极小正数/负数（依据当前符号）避免除零
        wt_safe = wt
        if torch.abs(wt_safe) < self.eps:
            wt_safe = torch.sign(wt_safe)
            wt_safe = self.eps if wt_safe == 0 else wt_safe * self.eps

        treatment = (logit_y - base) / wt_safe                # (B,1)

        # 可选：把 treatment 裁剪到 [0,1]
        if self.clamp_outputs:
            treatment = treatment.clamp(0.0, 1.0)

        return treatment
    


import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearSoftmaxFlowNet(nn.Module):
    """
    可逆规范化版本，且强制 w1 >= 0.5（通过 w1 = 0.5 + softplus(raw) 实现）
    """

    def __init__(self, model_config, data_config,
                 clamp_inputs=False, eps=1e-6, use_bias=True, slope=1.0):
        super().__init__()
        assert getattr(data_config, 'treatment_dim', 1) == 1 and getattr(data_config, 'target_dim', 1) == 1

        self.cov_dim = int(getattr(data_config, 'covariate_dim', 0))
        self.tau_dim = int(getattr(model_config, 'tau_dim', 1))
        self.clamp_inputs = bool(clamp_inputs)
        self.eps = float(eps)
        self.slope = slope

        # --- learnable params ---
        # 注意：self.w1 现在是“原始量”（未约束），真正用到的权重用 _w1_eff() 计算
        self.w1  = nn.Parameter(torch.empty(1))  # raw scalar for treatment
        self.w2  = nn.Parameter(torch.empty(self.cov_dim, 1)) if self.cov_dim > 0 else None
        self.w3  = nn.Parameter(torch.empty(self.tau_dim, 1)) if self.tau_dim > 0 else None
        self.bias = nn.Parameter(torch.empty(1)) if use_bias else None

        # --- init ---
        init_type = getattr(model_config, 'init_type', 'xavier_uniform')
        if init_type in ('xavier_uniform', 'default'):
            limit = (6.0 / 2.0) ** 0.5
            nn.init.uniform_(self.w1, -limit, limit)          # 原始量的随机初始化
            if self.w2 is not None: nn.init.xavier_uniform_(self.w2)
            if self.w3 is not None: nn.init.xavier_uniform_(self.w3)
            if self.bias is not None: nn.init.zeros_(self.bias)
        elif init_type == 'zeros':
            # 让 w1_eff 接近 0.5 的一种做法：给 raw 一个较小负值
            with torch.no_grad():
                self.w1.fill_(-10.0)  # softplus(-10)≈0 => w1_eff≈0.5
            if self.w2 is not None: nn.init.zeros_(self.w2)
            if self.w3 is not None: nn.init.zeros_(self.w3)
            if self.bias is not None: nn.init.zeros_(self.bias)
        elif init_type == 'half':
            # 希望 w1_eff≈1.0：softplus(raw)=0.5 => raw≈log(exp(0.5)-1)
            # with torch.no_grad():
            #     target = torch.tensor(0.5)  # softplus(raw)=0.5
            #     self.w1.copy_(torch.log(torch.exp(target) - 1.0))
            if self.w2 is not None: self.w2.data.fill_(self.slope)
            if self.w2 is not None: self.w2.data.fill_(1.0)
            if self.w3 is not None: self.w3.data.fill_(1.0)
            if self.bias is not None: self.bias.data.fill_(1.0)
        else:
            raise ValueError(f"Unsupported init_type: {init_type}")

        self._last_stats = None  # (a,b) with shape (1,1)

    def _w1_eff(self):
        """实际使用的 w1（>=0.5）。"""
        return 1.0 + F.softplus(self.w1)

    def _base(self, covariate, tau):
        base = 0.0
        if self.cov_dim > 0:
            base = base + (covariate @ self.w2)  # (B,1)
        if self.tau_dim > 0:
            base = base + (tau @ self.w3)        # (B,1)
        if self.bias is not None:
            base = base + self.bias              # (1,) -> broadcast
        return base

    @staticmethod
    def _batch_minmax(x):
        a = x.amin(dim=0, keepdim=True)  # (1,1)
        b = x.amax(dim=0, keepdim=True)  # (1,1)
        return a, b

    def forward(self, covariate, treatment, tau, return_stats=False, store_stats=False):
        if self.clamp_inputs:
            treatment = treatment.clamp(0.0, 1.0)

        w1_eff = self._w1_eff()                           # >= 0.5
        base = self._base(covariate, tau)                 # (B,1)
        if not torch.isfinite(base).all():
            raise ValueError("[forward] base has non-finite values.")

        logits = treatment * w1_eff + base                # (B,1)
        if not torch.isfinite(logits).all():
            raise ValueError("[forward] logits has non-finite values.")

        p = torch.sigmoid(logits)   
        p = logits                      # (B,1)
        if not torch.isfinite(p).all():
            raise ValueError("[forward] p has non-finite values.")

        a, b = self._batch_minmax(p)                      # (1,1), (1,1)
        denom = torch.where((b - a) > 0, b - a, torch.ones_like(b))  # b==a 时 y=0
        y = (p - a) / denom

        if store_stats:
            self._last_stats = (a, b)

        if return_stats:
            return y, a, b
        return y

    def inverse(self, covariate, target, tau, a=None, b=None, use_last_stats=False):
        if (a is None or b is None):
            if use_last_stats and self._last_stats is not None:
                a, b = self._last_stats
            else:
                raise ValueError("inverse requires (a,b). Provide them or set use_last_stats=True after a forward with store_stats=True.")

        # 还原内部概率
        p = target * (b - a) + a                          # (B,1)
        logit_p = torch.log(p) - torch.log(1.0 - p)       # (B,1)
        logit_p = p
        base = self._base(covariate, tau)      
        
        # print("target:", target)
        # print("base:",base)
        # print(self._w1_eff())
                   # (B,1)

        w1_eff = self._w1_eff()                           # >= 0.5，分母安全
        treatment = (logit_p - base) / w1_eff             
        # print("treatment", treatment)
        # print("\n\n\n\n\n")# (B,1)
        return treatment




# class LinearSoftmaxFlowNet(nn.Module):
#     """
#     forward(covariate, treatment, tau) -> target_probs (B, K), sum=1
#         Y = softmax( treatment * W1 + covariate @ W2 + tau @ W3 )

#     inverse(covariate, target_probs, tau) -> treatment (B, 1)
#         给定 (covariate, tau, target_probs) 估计 treatment。
#         注意：softmax 不可逆（logits 可加常数不变），这里通过“中心化后在 W1 方向的最小二乘投影”给出稳定估计。

#     Shapes
#     -------
#     covariate: (B, cov_dim)
#     treatment: (B, 1)                # 标量处理
#     tau:       (B, tau_dim)
#     target_probs: (B, K)             # 概率向量，和为 1
#     W1: (K,)                          # 被按元素乘到 treatment 上（广播）
#     W2: (cov_dim, K)
#     W3: (tau_dim, K)
#     """

#     def __init__(self, model_config, data_config,
#                  clamp_inputs=True, clamp_outputs=True, eps=1e-6):
#         super().__init__()

#         self.cov_dim = data_config.covariate_dim
#         self.tau_dim = getattr(model_config, 'tau_dim', 1)
#         # 输出类别数 K：优先 data_config.target_dim，否则取 model_config.num_classes
#         out_dim = getattr(data_config, 'target_dim', None)
#         if out_dim is None or out_dim < 2:
#             out_dim = getattr(model_config, 'num_classes', None)
#         assert out_dim is not None and out_dim >= 2, \
#             "Softmax 形式需要 target_dim/num_classes >= 2"

#         self.out_dim = out_dim
#         self.clamp_inputs = clamp_inputs   # 是否把 treatment 裁剪到 [0,1]
#         self.clamp_outputs = clamp_outputs # 是否把 inverse 输出的 treatment 裁剪到 [0,1]
#         self.eps = eps

#         # --- 可学习参数 ---
#         # W1: (K,), W2: (cov_dim, K), W3: (tau_dim, K)
#         self.W1 = nn.Parameter(torch.empty(self.out_dim))
#         self.W2 = nn.Parameter(torch.empty(self.cov_dim, self.out_dim))
#         self.W3 = nn.Parameter(torch.empty(self.tau_dim, self.out_dim))

#         # 初始化策略
#         init_type = getattr(model_config, 'init_type', 'xavier_uniform')
#         if init_type == 'half':
#             with torch.no_grad():
#                 self.W1.fill_(0.5)
#                 self.W2.fill_(0.0)
#                 self.W3.fill_(0.0)
#         elif init_type == 'zeros':
#             nn.init.zeros_(self.W1)
#             nn.init.zeros_(self.W2)
#             nn.init.zeros_(self.W3)
#         else:  # 'xavier_uniform' as default
#             # 对向量也用个小幅均匀分布
#             limit = (6.0 / (1.0 + self.out_dim)) ** 0.5
#             nn.init.uniform_(self.W1, -limit, limit)
#             nn.init.xavier_uniform_(self.W2)
#             nn.init.xavier_uniform_(self.W3)

#     def forward(self, covariate, treatment, tau):
#         """
#         返回 softmax 概率, 形状 (B, K)
#         """
#         if self.clamp_inputs:
#             treatment = treatment.clamp(0.0, 1.0)  # 仅裁剪 treatment，cov/tau 不裁剪

#         # (B,1)*(K,) -> (B,K) 逐元素广播
#         t_logits = treatment * self.W1
#         # (B,cov_dim)@(cov_dim,K) -> (B,K)
#         c_logits = covariate @ self.W2 if self.cov_dim > 0 else 0.0
#         # (B,tau_dim)@(tau_dim,K) -> (B,K)
#         tau_logits = tau @ self.W3 if self.tau_dim > 0 else 0.0

#         logits = t_logits + c_logits + tau_logits  # (B,K)
#         probs = F.softmax(logits, dim=1)           # (B,K)
#         return probs

#     @torch.no_grad()
#     def inverse(self, covariate, target_probs, tau):
#         """
#         估计 treatment (B,1)
#         思路：softmax(logits) 中 logits 可加常数不变，故对下式做“按类维度中心化”消除常数项：
#             Lc := center(log(target_probs))
#             Bc := center(covariate@W2 + tau@W3)
#             近似有：Lc ≈ center(treatment * W1) + Bc = treatment * center(W1) + Bc
#         从而最小二乘：
#             treatment = <center(W1), Lc - Bc> / (||center(W1)||^2 + eps)
#         """
#         # 安全 log 概率
#         y = target_probs
#         y = y.clamp(self.eps, 1.0)                 # 避免 log(0)
#         y = y / y.sum(dim=1, keepdim=True)         # 重新归一化（极端裁剪时）

#         # logits 的中心化 (B,K)
#         L = torch.log(y)
#         Lc = L - L.mean(dim=1, keepdim=True)

#         # base 的中心化 (B,K)
#         base = 0.0
#         if self.cov_dim > 0:
#             base = base + (covariate @ self.W2)
#         if self.tau_dim > 0:
#             base = base + (tau @ self.W3)
#         Bc = base - base.mean(dim=1, keepdim=True)

#         # center(W1)
#         W1c = self.W1 - self.W1.mean()             # (K,)
#         denom = (W1c * W1c).sum() + self.eps       # 标量

#         # 内积 <W1c, (Lc - Bc)> 沿类维度求和 -> (B,1)
#         numer = ((Lc - Bc) * W1c).sum(dim=1, keepdim=True)

#         treatment = numer / denom                   # (B,1)

#         if self.clamp_outputs:
#             treatment = treatment.clamp(0.0, 1.0)

#         return treatment
