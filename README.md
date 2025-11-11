# 测试目录

此目录用于存放项目的测试文件。

## 测试文件命名规范

- 单元测试: `test_*.py` 或 `*_test.py`
- 集成测试: `test_integration_*.py`
- 性能测试: `test_performance_*.py`

## 运行测试

```bash
# 运行所有测试
pytest tests/

# 运行特定测试文件
pytest tests/test_astar.py

# 运行测试并生成覆盖率报告
pytest tests/ --cov=. --cov-report=html
```

## 测试框架

- pytest: 测试运行器
- pytest-cov: 代码覆盖率
- unittest: Python标准测试库
