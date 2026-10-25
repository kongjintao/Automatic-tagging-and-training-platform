# MySQL 初始化说明

`backend/.env.example` 里的 `DATABASE_URL` 只是占位配置。复制为 `backend/.env` 后，必须改成你本机真实可用的 MySQL 账号和密码，否则执行 `python -m app.scripts.init_db` 会出现 `Access denied for user 'root'@'localhost'`。

## 推荐做法：创建项目专用账号

用你本机已有的 MySQL 管理员账号登录 MySQL：

```powershell
mysql -u root -p
```

如果 `mysql` 不在 PATH，可以使用 MySQL Workbench 执行下面 SQL，或使用类似路径：

```powershell
& "C:\Program Files\MySQL\MySQL Server 8.0\bin\mysql.exe" -u root -p
```

执行：

```sql
CREATE DATABASE IF NOT EXISTS vision_train
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

CREATE USER IF NOT EXISTS 'vision_train'@'localhost'
  IDENTIFIED BY 'VisionTrain123456';

GRANT ALL PRIVILEGES ON vision_train.* TO 'vision_train'@'localhost';
FLUSH PRIVILEGES;
```

然后把 `backend/.env` 里的数据库连接改成：

```env
DATABASE_URL=mysql+pymysql://vision_train:VisionTrain123456@127.0.0.1:3306/vision_train?charset=utf8mb4
```

再执行：

```powershell
cd backend
E:\Anaconda3\envs\py-zuoye\python.exe -m app.scripts.init_db
```

看到 `Database tables are ready.` 就表示表结构已经创建成功。

## 使用已有 root 账号

如果你想直接使用 root，也可以只创建数据库：

```sql
CREATE DATABASE IF NOT EXISTS vision_train
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
```

然后把 `backend/.env` 改成你的真实 root 密码：

```env
DATABASE_URL=mysql+pymysql://root:你的真实密码@127.0.0.1:3306/vision_train?charset=utf8mb4
```

如果密码里包含 `@`、`:`、`/`、`#`、`?`、`&` 等特殊字符，需要 URL 编码。比如 `@` 写成 `%40`。

## 常见错误

| 报错 | 原因 | 处理 |
|---|---|---|
| `Access denied for user 'root'@'localhost'` | `.env` 里的账号或密码不正确 | 改成真实密码，或按推荐做法创建 `vision_train` 专用账号 |
| `Unknown database 'vision_train'` | 数据库还没创建 | 先执行 `CREATE DATABASE` |
| `Can't connect to MySQL server` | MySQL 服务没启动或端口不是 3306 | 启动 MySQL 服务，或修改 `DATABASE_URL` 的主机和端口 |
| `Public Key Retrieval is not allowed` | MySQL 认证方式或客户端配置问题 | 优先使用 PyMySQL 当前连接串；仍失败时改用专用账号并重新授权 |
