# lauch system


python -m uvicorn modules.module3_counterfactual_machine.fastapi_main:app   --host 0.0.0.0 --port 8001 --workers 1


# Forward


curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "forward", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Academics"], "targets": "Academics:Arabic_Language_2425_Term2=80.58", "write_files": true }'

curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "forward", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Academics"], "targets": "Academics:Arabic_Language_2425_Term2=87.58", "write_files": true, "child":"Arts_2425_Term3" }'

curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "forward", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Academics"], "targets": "Academics:Arabic_Language_2425_Term2=80.58", "write_files": true, "child":"BMI" }'

# Inverse 



curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "inverse", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Academics"], "targets": "Academics:Arabic_Language_2425_Term3=80.58", "write_files": true, "parent": "Arabic_Language_2425_Term1" }'

curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "inverse", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Academics"], "targets": "Academics:Arabic_Language_2425_Term3=80.58", "write_files": true}'

# Pretrain


curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "pretrain", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration",  "write_files": true }'


# catalog 


curl -X POST "http://127.0.0.1:8001/run" \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "catalog",
    "student_id": "100004",
    "dataset": "kbza",
    "iteration": "8th_iteration",
    "categories": ["Academics"]
  }'