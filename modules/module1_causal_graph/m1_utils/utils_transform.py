import re

def transform_dot_file(original_dot_path, new_path):
    with open(original_dot_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    id_to_label = {}
    id_to_color = {}
    directed_edges = []
    undirected_edges = []

    for line in lines:
        # 修正的正则，兼容性更强
        node_match = re.match(r'(\d+)\s+\[.*label="?([^",\]]+)"?.*color=([^,\]]+)', line)
        if node_match:
            node_id, label, color = node_match.groups()
            id_to_label[node_id] = label.strip('"')
            id_to_color[node_id] = "red" if "red" in color.lower() else "blue"
            continue

        edge_match = re.match(r'(\d+)\s*->\s*(\d+)', line)
        if edge_match:
            src, tgt = edge_match.groups()
            if src in id_to_label and tgt in id_to_label:
                directed_edges.append(f'{id_to_label[src]} -> {id_to_label[tgt]}')
            continue

        edge_match = re.match(r'(\d+)\s*--\s*(\d+)', line)
        if edge_match:
            src, tgt = edge_match.groups()
            if src in id_to_label and tgt in id_to_label:
                undirected_edges.append(f'{id_to_label[src]} -- {id_to_label[tgt]}')
            continue

    node_lines = [f'{label} [color = {id_to_color[node_id]}];' for node_id, label in id_to_label.items()]

    output_lines = ["digraph {"]
    output_lines += sorted(set(node_lines))
    output_lines.append("subgraph Undirected {\nedge [dir=none, color=black]")
    output_lines += sorted(set(undirected_edges))
    output_lines.append("}")
    output_lines.append("subgraph Directed {\nedge [color=black]")
    output_lines += sorted(set(directed_edges))
    output_lines.append("}")
    output_lines.append("}")

    with open(new_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

    return str(new_path)
