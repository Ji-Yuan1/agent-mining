"""本地模拟的 OpenAI 兼容服务，仅用于离线验证「大模型解析」链路。

它不调用任何真实模型，只按句子里的关键词返回预先写好的 JSON，
用来证明 llm.py 的 HTTP 调用、JSON 校验与回退逻辑是通的。
真实使用时把 LLM_BASE_URL 指向真实服务即可，不需要这个脚本。

启动：python scripts/mock_llm_server.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer


def decide(sentence: str) -> dict:
    """按句子关键词返回预置的解析结果，模拟大模型输出。"""
    if re.search(r'相关|关系|热力', sentence):
        return {'task_type': 'visualize', 'dataset_hint': '', 'algorithm': '',
                'chart': 'heatmap', 'n_clusters': None, 'n_components': None,
                'need_metrics': False, 'need_plot': True,
                'standardize': False, 'normalize': False, 'fill_missing': False,
                'reason': '用户在问两列之间有没有关系，对应相关性热力图'}
    if re.search(r'散点|直方|箱线|热力|画|图', sentence):
        return {'task_type': 'visualize', 'dataset_hint': '', 'algorithm': '',
                'chart': 'scatter' if '散点' in sentence else 'hist',
                'n_clusters': None, 'n_components': None,
                'need_metrics': False, 'need_plot': True,
                'standardize': False, 'normalize': False, 'fill_missing': False,
                'reason': '用户只要看图表，判定为可视化任务'}
    if re.search(r'分(?:成|为|做)?\s*(?:\d+|[一二三四五六七八九十])?\s*(?:类|群|组)', sentence) \
            or re.search(r'聚一聚|聚类|分堆|人群', sentence):
        n = None
        match = re.search(r'(\d+|[一二三四五六七八九十])\s*(类|群|组)', sentence)
        if match:
            n = match.group(1)
        return {'task_type': 'clustering', 'dataset_hint': '', 'algorithm': 'KMeans',
                'chart': '', 'n_clusters': n, 'n_components': None,
                'need_metrics': True, 'need_plot': True,
                'standardize': True, 'normalize': False, 'fill_missing': False,
                'reason': '用户要求把样本分组，判定为聚类任务'}
    if re.search(r'房价|价格|销量|预测.*数值', sentence):
        return {'task_type': 'regression', 'dataset_hint': '', 'algorithm': '',
                'chart': '', 'n_clusters': None, 'n_components': None,
                'need_metrics': True, 'need_plot': False,
                'standardize': False, 'normalize': False, 'fill_missing': False,
                'reason': '用户要预测连续数值，判定为回归'}
    if re.search(r'流失|跑掉|会不会|是否|预测|判别|分类|好坏|哪些人', sentence):
        algo = '决策树'
        for name in ('随机森林', '朴素贝叶斯', 'KNN', 'SVM', '逻辑回归'):
            if name.lower() in sentence.lower():
                algo = name
                break
        return {'task_type': 'classification', 'dataset_hint': '', 'algorithm': algo,
                'chart': '', 'n_clusters': None, 'n_components': None,
                'need_metrics': True, 'need_plot': False,
                'standardize': False, 'normalize': False, 'fill_missing': True,
                'reason': '用户在问个体是否会流失，属于二分类预测'}
    return {'task_type': 'unknown', 'dataset_hint': '', 'algorithm': '',
            'chart': '', 'n_clusters': None, 'n_components': None,
            'need_metrics': False, 'need_plot': False,
            'standardize': False, 'normalize': False, 'fill_missing': False,
            'reason': '句子中没有任何数据挖掘动作'}


class Handler(BaseHTTPRequestHandler):
    """最小 HTTP 处理器：只实现 POST /v1/chat/completions，返回 OpenAI 兼容结构。"""
    def do_POST(self):  # noqa: N802
        """读取请求里的用户句子，交给 decide() 生成响应 JSON。"""
        length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(length).decode('utf-8') or '{}')
        messages = body.get('messages') or []
        sentence = ''
        for message in messages:
            if message.get('role') == 'user':
                sentence = message.get('content', '')
        result = decide(sentence)
        content = json.dumps(result, ensure_ascii=False)
        payload = {
            'id': 'chatcmpl-mock',
            'object': 'chat.completion',
            'model': body.get('model', 'mock'),
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': content}}],
            'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
        }
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # 静默，避免刷屏
        """覆盖父类日志输出，保持测试终端安静。"""
        return


def main() -> None:
    """解析 --port 参数并启动本地 HTTP 服务。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    print(f'mock OpenAI 服务已启动：http://127.0.0.1:{args.port}/v1/chat/completions')
    HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
