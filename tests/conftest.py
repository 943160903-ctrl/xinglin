"""测试全局配置。"""

import logging

# milvus-lite 在 atexit 时会用 logging.info 写已关闭的 pytest 捕获流，
# 产生无害但很吵的 "I/O operation on closed file"；降低其日志级别即可。
logging.getLogger("milvus_lite").setLevel(logging.WARNING)
