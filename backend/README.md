# Backend

FastAPI 后端模块，负责 MySQL 元数据、数据集导入、标注、训练任务、模型仓库和 DeepSeek Agent 代理。

## Run

```powershell
cd backend
copy .env.example .env
# First edit .env and set DATABASE_URL. See ../docs/mysql-setup.md.
E:\Anaconda3\envs\py-zuoye\python.exe -m pip install -r requirements.txt
E:\Anaconda3\envs\py-zuoye\python.exe -m app.scripts.init_db
E:\Anaconda3\envs\py-zuoye\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Worker

```powershell
cd backend
E:\Anaconda3\envs\py-zuoye\python.exe -m celery -A app.workers.celery_app.celery_app worker -Q training --loglevel=info
```

## Notes

- `.env.example` 只放占位符，不放真实 API Key。
- Agent 只读分析，不能直接执行训练、删除、部署等操作。
- 训练模型参数通过 `training/adapters/` 做适配，不能把前端参数直接拼进命令。
- 训练正常完成时模型状态为 `completed`；已有检查点的训练被停止时，模型状态为 `interrupted`。
- `best.pt` 作为推理权重，`last.pt` 作为恢复训练权重。停止后的同一任务再次启动时会优先从 `last.pt` 续训。
