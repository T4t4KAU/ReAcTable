#!/usr/bin/env python3
"""ReAcTable 统一配置加载器（纯环境变量驱动，无外部依赖）。

所有 run_*.py 脚本通过 `from config import cfg` 使用。
配置来源：环境变量（由 env.sh 导出）> .env 文件 > 内置默认值。

可调环境变量（详见 env.sh）:
  REACTABLE_API_KEY              API Key
  REACTABLE_BASE_URL             API Base URL
  REACTABLE_MODEL                模型名
  REACTABLE_N_THREADS            并发线程数
  REACTABLE_REPEAT_TIMES         投票重复次数
  REACTABLE_PROGRAM / TEMPLATE / NN_DEMO / MAX_DEMO
  REACTABLE_PRICE_INPUT_CACHE_HIT / _MISS / _OUTPUT   价格 (USD/1M tokens)
  TABFACT_LIMIT / WIKITQ_LIMIT / TABLEBENCH_LIMIT     各数据集默认条数
"""
import os
from pathlib import Path

try:
    import dotenv
except ImportError:
    dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / '.env'


def _load_env():
    if ENV_FILE.exists() and dotenv is not None:
        return dotenv.dotenv_values(str(ENV_FILE))
    return {}


def _get(key, default='', env=None):
    """优先级: os.environ > 传入的 env dict > default。"""
    if key in os.environ:
        return os.environ[key]
    if env and key in env:
        return env[key]
    return default


def _get_int(key, default, env=None):
    val = _get(key, None, env)
    if val is None or val == '':
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _get_float(key, default, env=None):
    val = _get(key, None, env)
    if val is None or val == '':
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _get_bool(key, default, env=None):
    val = _get(key, None, env)
    if val is None:
        return default
    return str(val).lower() in ('1', 'true', 'yes', 'y', 'on')


class Config:
    """全局配置单例，属性即配置项。"""
    def __init__(self):
        env = _load_env()

        # ---- API 配置 ----
        self.api_key = _get('REACTABLE_API_KEY', '', env) or env.get('OPENAI_API_KEY', '')
        self.base_url = _get('REACTABLE_BASE_URL', '', env) or env.get('OPENAI_BASE_URL', '')

        # ---- 模型 ----
        self.model_name = _get('REACTABLE_MODEL', 'deepseek-v4-pro', env)

        # ---- 运行参数 ----
        self.program = _get('REACTABLE_PROGRAM', 'sql-py', env)
        self.template = _get('REACTABLE_TEMPLATE', 'original-sql-py-no-intermediate', env)
        self.nn_demo = _get_bool('REACTABLE_NN_DEMO', False, env)
        self.max_demo = _get_int('REACTABLE_MAX_DEMO', 5, env)
        self.n_threads = _get_int('REACTABLE_N_THREADS', 8, env)
        self.repeat_times = _get_int('REACTABLE_REPEAT_TIMES', 5, env)

        # ---- 各数据集默认条数 ----
        self.limit_tabfact = _get_int('TABFACT_LIMIT', 1998, env)
        self.limit_wikitq = _get_int('WIKITQ_LIMIT', 4344, env)
        self.limit_tablebench = _get_int('TABLEBENCH_LIMIT', 493, env)

        # ---- 价格（USD / 1M tokens）----
        self.price_input_cache_hit = _get_float('REACTABLE_PRICE_INPUT_CACHE_HIT', 0.0, env)
        self.price_input_cache_miss = _get_float('REACTABLE_PRICE_INPUT_CACHE_MISS', 0.0, env)
        self.price_output = _get_float('REACTABLE_PRICE_OUTPUT', 0.0, env)

        # ---- 路径 ----
        self.project_root = str(PROJECT_ROOT)
        self.tabfact_dir = str(PROJECT_ROOT / 'dataset' / 'tablefact')
        self.wikitq_base = str(PROJECT_ROOT / 'dataset' / 'WikiTableQuestions')
        self.tablebench_data = str(PROJECT_ROOT / 'tablebench_source' / 'TableBench.jsonl')
        self.tablebench_csv_dir = str(PROJECT_ROOT / 'dataset' / 'TableBench' / 'csv')

    def setup_openai(self):
        """配置 openai 全局客户端，run_*.py 在开头调用一次即可。"""
        import openai
        if self.api_key:
            openai.api_key = self.api_key
        if self.base_url:
            openai.base_url = self.base_url

    def cost_str(self):
        """返回当前模型的价格说明字符串。"""
        return (f"Model: {self.model_name} | "
                f"Input(cache miss): ${self.price_input_cache_miss}/1M | "
                f"Input(cache hit): ${self.price_input_cache_hit}/1M | "
                f"Output: ${self.price_output}/1M")

    def __repr__(self):
        return (f"Config(model={self.model_name}, base_url={self.base_url}, "
                f"threads={self.n_threads}, repeat={self.repeat_times}, "
                f"template={self.template})")


cfg = Config()
