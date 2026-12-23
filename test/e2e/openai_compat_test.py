"""Run against a live server with dense FFN. Requires openai and jsonschema.

python3 test/e2e/openai_compat_test.py --url http://127.0.0.1:8000
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request

import jsonschema
from openai import BadRequestError, NotFoundError, OpenAI

CITY = {
    "type": "object", "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "additionalProperties": False, "required": ["city"],
}
MESSAGES = [{"role": "user", "content": "Only output London."}]


def spec(schema):
    return {"name": "location", "schema": schema, "strict": True}


def chat_format(schema):
    return {"type": "json_schema", "json_schema": spec(schema)}


def check_usage(chunks, usage):
    assert chunks[-1].choices == [] and chunks[-1].usage == usage, chunks
    assert all(c.choices and c.usage is None for c in chunks[:-1])
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert usage.prompt_tokens > 0 and usage.completion_tokens > 0


def raw_post(base_url, path, payload, headers=None):
    data = json.dumps(payload).encode()
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def raw_sse_close(base_url, path, payload):
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=30)
    try:
        conn.request("POST", path, json.dumps(payload), {
            "Content-Type": "application/json",
            "Connection": "close",
        })
        resp = conn.getresponse()
        body = resp.read().decode()
        return resp.status, body
    finally:
        conn.close()


def check_errors(client, model):
    base_url = str(client.base_url).rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    for create, params in [
        (client.chat.completions.create, {"messages": MESSAGES}),
        (client.completions.create, {"prompt": "Hello"}),
        (client.responses.create, {"input": "Hello"}),
    ]:
        for streaming in (False, True):
            try:
                create(model=model + "-missing", **params, stream=streaming)
                raise AssertionError("missing model accepted")
            except NotFoundError as exc:
                assert exc.code == "model_not_found"
            try:
                create(model=model, **params, stream=streaming, temperature=1001)
                raise AssertionError("invalid temperature accepted")
            except BadRequestError:
                pass
    for schema in [dict(CITY, required=["unknown"]), dict(CITY, allOf=[CITY]),
                   dict(CITY, properties={"city": {"type": "string", "pattern": "^Paris$"}})]:
        try:
            client.chat.completions.create(model=model, messages=MESSAGES, stream=True,
                                           response_format=chat_format(schema))
            raise AssertionError("unsupported constraint accepted")
        except BadRequestError:
            pass
    # Non-object fields/bodies and invalid scalar types must fail cleanly with HTTP 400 and never leak jsoncpp errors.
    for path, payload in [
        ("/v1/chat/completions", {"messages": MESSAGES, "response_format": "json_schema"}),
        ("/v1/responses", {"input": "Hello", "text": "plain"}),
        ("/v1/completions", ["not", "an", "object"]),
        ("/v1/chat/completions", {"messages": MESSAGES, "stream": "true"}),
        ("/v1/chat/completions", {"messages": MESSAGES, "top_p": "0.9"}),
        ("/v1/chat/completions", {"messages": MESSAGES, "stream": False, "stream_options": "bad"}),
        ("/v1/responses", {"messages": MESSAGES, "max_tokens": "bad"}),
    ]:
        status, body = raw_post(base_url, path, payload)
        assert status == 400 and "Json::Value::" not in body, (path, status, body)
        if path == "/v1/responses" and "messages" in payload:
            assert "use input and text.format with responses" in body, body
    # Nullable optional OpenAI fields should be accepted cleanly without coercing top_p/top_k to 0.
    for path, payload in [
        ("/v1/chat/completions", {"messages": MESSAGES, "max_completion_tokens": None, "max_tokens": 4}),
        ("/v1/chat/completions", {"messages": MESSAGES, "max_tokens": None, "temperature": None,
                                  "top_p": None, "top_k": None, "max_completion_tokens": 4}),
        ("/v1/responses", {"input": "Hello", "max_output_tokens": None, "max_tokens": 4}),
        ("/v1/completions", {"prompt": "Hello", "max_tokens": 4, "n": None,
                             "best_of": None, "echo": None, "response_format": None}),
    ]:
        status, body = raw_post(base_url, path, payload)
        assert status == 200, (path, status, body)


def check_chat(client, model):
    create = client.chat.completions.create
    args = dict(model=model, messages=MESSAGES, max_tokens=32, temperature=0)
    greedy = create(**args)
    reference = create(**dict(args, temperature=1), extra_body={"top_k": 1})
    assert greedy.choices == reference.choices
    assert all(c.usage is None for c in create(**args, stream=True))
    args["response_format"] = chat_format(CITY)
    result = create(**args)
    assert json.loads(result.choices[0].message.content) == {"city": "Paris"}
    assert result.choices[0].finish_reason == "stop"
    for size in [1, 100]:
        chunks = list(create(**args, stream=True, stream_options={"include_usage": True},
                             extra_body={"chunk_size": size}))
        check_usage(chunks, result.usage)
        assert chunks[-2].choices[0].finish_reason == "stop"
        assert "".join(c.choices[0].delta.content or "" for c in chunks[:-1]) == result.choices[0].message.content
    assert create(**dict(args, max_tokens=1)).choices[0].finish_reason == "length"

    for inner in [{"type": "array", "items": {"type": "number"}}, {"type": "string"},
                  {"type": "integer"}, {"type": "null"}]:
        schema = {"type": "object", "properties": {"value": inner}}
        value = create(model=model, temperature=0, max_tokens=64, response_format=chat_format(schema),
                       messages=[{"role": "user", "content": "Reply in JSON. Set value to 1."}])
        assert value.choices[0].finish_reason == "stop"
        jsonschema.validate(json.loads(value.choices[0].message.content), schema)

    def concurrent_request(i):
        if i % 2:
            return create(**dict(args, response_format={"type": "text"})).choices[0].message.content
        schema = dict(CITY, properties={
            "city": {"const": "巴黎" + str(i)}, "country": {"enum": ["France", "法国"]},
            "info": {"type": "object", "properties": {"capital": {"type": "boolean"}}},
            "rank": {"type": "integer", "enum": [1, 12]},
        })
        result = create(**dict(args, response_format=chat_format(schema), temperature=0.8,
                               max_tokens=96, top_p=1))
        jsonschema.validate(json.loads(result.choices[0].message.content), schema)
        return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, value in enumerate(pool.map(concurrent_request, range(6))):
            if i % 2:
                assert value and not value.startswith('{"city"'), value


def check_completions(client, model):
    # The legacy SDK reuses the non-streaming type for SSE, where finish_reason is null
    # until the terminal choice. Exercise the normal SDK parser and check each row below.
    normal = OpenAI(base_url=client.base_url, api_key=client.api_key, max_retries=0)
    for prompt in ["English: Hello\n\nChinese:", ["Hi", "English: Hello\n\nChinese:"]]:
        args = dict(model=model, prompt=prompt, max_tokens=6, temperature=0)
        result = client.completions.create(**args)
        assert result.object == "text_completion"
        chunks = list(normal.completions.create(**args, stream=True, stream_options={"include_usage": True},
                                                extra_headers={"Connection": "close"}))
        check_usage(chunks, result.usage)
        for choice in result.choices:
            row = [v for c in chunks for v in c.choices if v.index == choice.index]
            assert [c.finish_reason for c in row if c.finish_reason] == [choice.finish_reason]
            assert "".join(c.text for c in row) == choice.text
    # String stop + Connection: close + include_usage on raw SSE.
    base_url = str(client.base_url).rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    status, raw = raw_sse_close(base_url, "/v1/completions", {
        "prompt": ["1, 2, 3, 4,", "Hello world"],
        "max_tokens": 12,
        "temperature": 0,
        "stop": "\n",
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    assert status == 200, (status, raw)
    events = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    assert events and events[-1] == "[DONE]", events
    usage_ev = json.loads(events[-2])
    assert usage_ev["choices"] == [] and usage_ev["usage"]["total_tokens"] > 0, usage_ev


def check_responses(client, model):
    args = dict(model=model, temperature=0, instructions="Reply in JSON.",
                input=[{"role": "user", "content": [{"type": "input_text", "text": "Only output London."}]}],
                text={"format": {"type": "json_schema", **spec(CITY)}}, max_output_tokens=32)
    result = client.responses.create(**args)
    assert result.status == "completed" and json.loads(result.output_text) == {"city": "Paris"}
    with client.responses.stream(**args, extra_headers={"Connection": "close"}) as stream:
        events = list(stream)
        final = stream.get_final_response()
    assert events[0].type == "response.created" and events[-1].type == "response.completed"
    assert "".join(e.delta for e in events if e.type == "response.output_text.delta") == result.output_text
    assert final.output_text == result.output_text and final.usage == result.usage
    assert final.usage.input_tokens + final.usage.output_tokens == final.usage.total_tokens
    short = list(client.responses.create(input="Hello", model=model, stream=True, max_output_tokens=1))
    assert short[-1].type == "response.incomplete"
    assert short[-1].response.incomplete_details.reason == "max_output_tokens"
    base_url = str(client.base_url).rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    status, raw = raw_sse_close(base_url, "/v1/responses", {
        "input": "Say hi", "max_output_tokens": 4, "temperature": 0, "stream": True,
    })
    assert status == 200, (status, raw)
    ev_types = [line[7:] for line in raw.splitlines() if line.startswith("event: ")]
    assert ev_types and ev_types[0] == "response.created", ev_types
    assert ev_types[-1] in ("response.completed", "response.incomplete"), ev_types


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    args = parser.parse_args()
    api = OpenAI(base_url=args.url.rstrip("/") + "/v1", api_key=os.environ.get("PASSWORD") or "local",
                 max_retries=0, _strict_response_validation=True)
    models = api.models.list()
    loaded = args.model or getattr(models, "loaded", None) or models.data[0].id
    for check in (check_errors, check_chat, check_completions, check_responses):
        check(api, loaded)
        print("PASS", check.__name__)
