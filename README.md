# Automatic Tagging & Training Platform (VisionTrain Studio)

视觉任务自动化训练与标注平台 —— 从图片上传、可视化标注、数据集版本管理，到异步模型训练与指标实时监控的**一站式闭环系统**。

![标注工作台](screenshots/annotation-workspace.png)

## 功能特性

- 🖌️ **可视化标注工作台** — Fabric.js Canvas 画布，矩形框 / 多边形标注，自定义标签体系
- 🗂️ **数据集版本管理** — 自动生成 YOLO / U-Net 格式目录与配置文件，版本可追溯
- ⚙️ **异步训练引擎** — Celery + Redis 任务队列，Worker 真实拉起 PyTorch / ultralytics 训练进程
- 📈 **实时训练监控** — 训练日志与 loss / mIoU / Accuracy 曲线实时刷新，支持启停控制
- 🧠 **多任务类型** — 目标检测 / 图像分类 / 语义分割（U-Net）统一编排
- 🔐 **账户与项目体系** — JWT 登录态，多项目 / 多数据集隔离

## 系统架构

```text
Vue3 前端 (标注 · 监控)
      ↓ RESTful / JWT
FastAPI 后端 (SQLAlchemy · Pydantic)
      ↓                ⇅
   MySQL         Celery + Redis 任务队列
(项目/数据集/标注)        ↓
                   训练 Worker (ultralytics YOLO / U-Net)
                        ↓
                   模型权重 + 逐 epoch 指标回写
```

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 前端 | Vue 3 · TypeScript · Vite · Element Plus · ECharts · Fabric.js · Pinia |
| 后端 | FastAPI · SQLAlchemy · Pydantic · python-jose (JWT) · Celery |
| 数据 / 训练 | MySQL · Redis · PyTorch · ultralytics (YOLO) · U-Net |
| 运维 | Uvicorn · Nginx · 阿里云 ECS |

## 目录结构

```text
backend/    FastAPI 服务（api / models / 训练任务编排 / Celery worker）
frontend/   Vue3 前端（标注工作台 / 数据集管理 / 训练监控）
storage/    本地上传、导出与训练产物目录（运行时生成，不入库）
docs/       设计文档
```

## 快速开始

环境要求：Python 3.10+、Node.js 18+、MySQL 8、Redis。

### 1. 后端

```bash
cd backend
cp .env.example .env          # 修改 DATABASE_URL / REDIS_URL 等
pip install -r requirements.txt
python -m app.scripts.init_db # 初始化数据表

# 启动 API（首次启动后创建管理员账号，见下方说明）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 训练队列（另开终端，需 Redis）
celery -A app.workers.celery_app worker --loglevel=info
```

> **初始账号**：首次部署时调用 `POST /api/auth/bootstrap-admin`（body 传 `username` / `password`）创建管理员，仅允许创建一次。

### 2. 前端

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

## 数据集下载

平台不带数据集与训练权重入库，以下为本项目验证过的三个公开数据集：

| 数据集 | 任务 | 规模 | 下载 |
| --- | --- | --- | --- |
| Kvasir-SEG | 语义分割（息肉） | 1000 图 + 掩码 | <https://datasets.simula.no/kvasir-seg/> |
| Cifar-10 | 图像分类（10 类） | 60000 张 32×32 | <https://www.cs.toronto.edu/~kriz/cifar.html> |
| Dogs vs. Cats | 二分类 | 25000 张 | <https://www.kaggle.com/c/dogs-vs-cats> |

## 复现训练

1. 打开前端并用管理员账号登录 → 「项目」页创建项目与数据集（选择任务类型）
2. 进入数据集管理页，上传图片（或校验导入压缩包），添加标签 / 掩码
3. 生成数据集版本（自动导出训练格式）
4. 点击版本行「训练」→ 选择模型与参数，创建训练任务
5. 训练监控页点击「开始训练」，Worker 按下方配置真实训练

三个已验证的复现配置（均 50 epoch）与实测结果：

| 任务 | 模型 | 数据集 | 关键指标 |
| --- | --- | --- | --- |
| 语义分割 | U-Net | Kvasir-SEG | mIoU **0.66** · Dice **0.77** · 像素准确率 0.89 |
| 图像分类 | YOLO26n-cls | Cifar-10 | Top-1 **96.1%** · Top-5 99.9% |
| 图像分类 | YOLO26n-cls | Dogs vs. Cats | Top-1 **97.9%** · Top-5 100% |

### 训练曲线（平台实录数据）

| U-Net / Kvasir-SEG | YOLO26n / Cifar-10 | YOLO26n / 猫狗 |
| :---: | :---: | :---: |
| ![unet](screenshots/curve-unet.png) | ![cifar](screenshots/curve-cifar.png) | ![catdog](screenshots/curve-catdog.png) |

![数据集管理](screenshots/dataset-management.png)

## 说明

- 数据集、训练产物与模型权重均不入库（见 `.gitignore` 与 `storage/` 结构）
- 本地密钥（`.env`）不入库，示例见 `backend/.env.example`
- 更多设计细节见 `implementation-plan.md` 与 `docs/`
