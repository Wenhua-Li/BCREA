# core — SWTA 公共代码包：模型 / CPU+GPU 构造式解码器 / KCEA 多解池生成器 / 实例 I/O / 鲁棒度量。
#
# 约定：NumPy 向量化优先；旧 CLI 默认 1000·N nominal FEs，正式任务使用统一解码预算。
# 修改公共接口时同步更新调用方和相关测试。
