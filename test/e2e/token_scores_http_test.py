#!/usr/bin/env python3
"""Exercise token scores against a running Lightning HTTP backend."""
import argparse
import concurrent.futures
import math

from http_e2e_test import Suite, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--password')
    parser.add_argument('--output')
    parser.add_argument('--atol', type=float, default=0.05)
    suite = Suite(parser.parse_args())
    prompt = 'User: Hello, 世界!\n\nAssistant:'
    batch = '/v1/batch/completions'
    options = dict(contents=[prompt], max_tokens=8, temperature=1, top_k=65536,
                   top_p=1, alpha_presence=0, alpha_frequency=0, stop=[])

    def score(**kwargs):
        response = suite.call('/v1/score', dict(prompt=prompt, **kwargs))
        require(response['object'] == 'score')
        return response['choices'][0]['logprobs']

    def compare(a, b):
        require(a['prompt_token_ids'] == b['prompt_token_ids'] and a['prompt_token_ids'])
        require(a['token_ids'] == b['token_ids'] and a['token_ids'])
        for obj in (a, b):
            require(len(obj['token_ids']) == len(obj['token_logprobs']))
            require(all(math.isfinite(v) and v <= 0 for v in obj['token_logprobs']))
        error = max(abs(x-y) for x, y in zip(a['token_logprobs'], b['token_logprobs']))
        require(error <= suite.args.atol, error)

    def replay(stream):
        result = suite.call(batch, dict(options, stream=stream, logprobs=True))
        if stream:
            require(result[-1] == '[DONE]')
            result = result[-2]
        choice = result['choices'][0]
        require(choice['finish_reason'])
        sampled = choice['logprobs']
        require(len(sampled['token_ids']) == 8)
        compare(sampled, score(token_ids=sampled['token_ids']))

    text = score(completion='你好, world!')
    compare(text, score(token_ids=text['token_ids']))
    require(score(token_ids=[0, 1, 0])['token_ids'] == [0, 1, 0])
    require('logprobs' not in suite.call(batch, options)['choices'][0])
    for bad in ({}, dict(completion=''), dict(token_ids=[-1]), dict(token_ids=[1.5]),
                dict(token_ids=[0], completion='x'), dict(completion='x', stream=True)):
        suite.call('/v1/score', dict(prompt=prompt, **bad), expected=400)
    for bad in (dict(top_k=1), dict(alpha_presence=1), dict(contents=['a', 'b'])):
        suite.call(batch, dict(options, logprobs=True, **bad), expected=400)
    replay(False)
    replay(True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(replay, [True, False, True, False]))
    print('PASS token scores', suite.output)


if __name__ == '__main__':
    main()
