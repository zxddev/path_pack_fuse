# Shell脚本目录

此目录用于存放项目的Shell脚本。

## 脚本命名规范

- 启动脚本: `start_*.sh`
- 停止脚本: `stop_*.sh`
- 部署脚本: `deploy_*.sh`
- 工具脚本: `util_*.sh`

## 脚本示例

### 启动服务
```bash
#!/bin/bash
# start_service.sh
cd "$(dirname "$0")/.."
source venv_astar/bin/activate
python path_pack_fuse_v9.py
```

### 停止服务
```bash
#!/bin/bash
# stop_service.sh
pkill -f path_pack_fuse_v9.py
```

## 使用方法

```bash
# 添加执行权限
chmod +x sh/start_service.sh

# 运行脚本
./sh/start_service.sh
```
