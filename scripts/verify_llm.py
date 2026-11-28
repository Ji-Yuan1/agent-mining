"""端到端验证「大模型解析」链路：本地起 mock OpenAI 服务，真实走一遍 HTTP。

证明的是：llm.parse 真的发出了 HTTP 请求、解析了响应、校验成内部结构，
并且 executor 用的是大模型给出的意图而不是规则。

用法：python scripts/verify_llm.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from mock_llm_server import Handler  # noqa: E402
from core.agent import executor, llm  # noqa: E402

PORT = 0  # 0 交给系统分配空闲端口，避免与本机已占用端口冲突


def serve() -> HTTPServer:
    server = HTTPServer(('127.0.0.1', PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    server = serve()
    port = server.server_address[1]
    os.environ['LLM_API_KEY'] = 'mock-key'
    os.environ['LLM_BASE_URL'] = f'http://127.0.0.1:{port}/v1'
    os.environ['LLM_MODEL'] = 'mock-model'

    print(f'接口配置：{llm.config()["model"]} @ {llm.config()["base_url"]}')

    for sentence in ['帮我看看这些会员会不会流失，用决策树跑一下',
                     '把这些人分成三类看看',
                     '给我画个散点图']:
        parsed = llm.parse(sentence)
        print(f'\n[HTTP 解析] {sentence}')
        print(f'  任务类型={parsed["task_type"]} 算法={parsed["algorithm"]} '
              f'图表={parsed["chart"]} n_clusters={parsed["n_clusters"]} '
              f'来源={parsed["source"]}' if parsed else '  解析失败')

    print('\n[完整执行] 数据集 u_91d9deb6ff（健身会员流失演示）')
    result = executor.run_task('帮我看看这些会员会不会流失，用决策树跑一下，给出准确率',
                               dataset_id='u_91d9deb6ff', save_record=False, use_llm=True)
    print(f'  解析来源={result["parser"]}')
    print(f'  意图={result["intent"]["task_type"]} 算法={result["intent"]["algorithm"]}')
    print(f'  状态={result["status"]}')
    metrics = (result.get('result') or {}).get('metrics') or {}
    for key in ('accuracy', 'precision', 'recall', 'f1'):
        if key in metrics:
            print(f'  {key}={metrics[key]}')
    trace = result['result'].get('trace') or []
    print(f'  步骤={[step["tool_id"] for step in trace]}')
    print('\n[回退] 断开配置后是否还能跑')
    os.environ.pop('LLM_API_KEY')
    print(f'  available={llm.available()}，规则解析类型='
          f'{executor.run_task("把鸢尾花分成 3 类，看看每类长什么样", save_record=False, use_llm=True)["parser"]}')
    server.shutdown()


if __name__ == '__main__':
    main()
