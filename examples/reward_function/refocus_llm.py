# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

import aiohttp


FINAL_ANSWER_RE = re.compile(
    r"FINAL\s+ANSWER\s*:\s*(.*?)(?=(?:\s+TERMINATE\b)|(?:\n[A-Z][A-Z _-]{0,30}:)|\Z)",
    re.IGNORECASE | re.DOTALL,
)

REQUEST_TIMEOUT_SEC = float(os.environ.get("JUDGE_REQUEST_TIMEOUT", "60"))
CONNECT_TIMEOUT_SEC = float(os.environ.get("JUDGE_CONNECT_TIMEOUT", "15"))
MAX_RETRIES = int(os.environ.get("JUDGE_MAX_RETRIES", "3"))
CONCURRENCY = int(os.environ.get("JUDGE_CONCURRENCY", "32"))


def extract_final_answer(predict: str) -> str:
    matches = FINAL_ANSWER_RE.findall(predict or "")
    if not matches:
        return ""
    answer = matches[-1].strip()
    answer = re.sub(r"\s+", " ", answer)
    return answer.strip(" \t\r\n.。")


def extract_result(text: str) -> bool:
    values = re.findall(r"<(.*?)>", text or "")
    return bool(values and values[-1].strip() == "|YES|")


def _read_json(path: str) -> Dict[str, object]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _env_first(name: str, data: Dict[str, object], key: str, default: str = "") -> str:
    return str(os.environ.get(name) or data.get(key) or default).strip()


def load_judge_config() -> Dict[str, object]:
    data = _read_json("./judge/judge_info.json")
    data.update(_read_json("./judge/judge_info.local.json"))
    return {
        "host": _env_first("JUDGE_HOST", data, "host"),
        "openrouter_api_key": (
            os.environ.get("JUDGE_OPENROUTER_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or str(data.get("openrouter_api_key") or data.get("openrouter_key") or "")
        ).strip(),
        "openrouter_model": _env_first("JUDGE_OPENROUTER_MODEL", data, "openrouter_model", "deepseek-v3.2"),
        "openrouter_base_url": _env_first(
            "JUDGE_OPENROUTER_BASE_URL",
            data,
            "openrouter_base_url",
            "https://openrouter.ai/api/v1/chat/completions",
        ),
        "openrouter_http_referer": _env_first("JUDGE_OPENROUTER_HTTP_REFERER", data, "openrouter_http_referer"),
        "openrouter_app_title": _env_first("JUDGE_OPENROUTER_APP_TITLE", data, "openrouter_app_title", "mini_chartqa"),
        "temperature": float(os.environ.get("JUDGE_TEMPERATURE", data.get("temperature", 0))),
        "max_tokens": int(os.environ.get("JUDGE_MAX_TOKENS", data.get("max_tokens", 32))),
    }


async def _post_once(session: aiohttp.ClientSession, url: str, payload: Dict[str, object], headers: Optional[Dict[str, str]]):
    async with session.post(url, json=payload, headers=headers) as response:
        if response.status == 200:
            return True, await response.json(), None
        text = await response.text()
        retry = response.status in (408, 425, 429, 500, 502, 503, 504)
        return False, {"error": response.status, "text": [text]}, retry


async def fetch(
    session: aiohttp.ClientSession,
    prompt: str,
    semaphore: asyncio.Semaphore,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    openrouter_model: Optional[str] = None,
    temperature: float = 0,
    max_tokens: int = 32,
):
    use_chat_format = headers is not None and bool(openrouter_model)
    if use_chat_format:
        payload = {
            "model": openrouter_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
    else:
        payload = {
            "prompt": prompt,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    async with semaphore:
        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                ok, data, retry = await _post_once(session, url, payload, headers)
                if ok:
                    if use_chat_format:
                        choices = data.get("choices") if isinstance(data, dict) else None
                        if isinstance(choices, list) and choices:
                            msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
                            return {"text": [str(msg.get("content") or "")], "raw": data}
                        return {"text": [""], "raw": data}
                    return data
                if not retry:
                    return data
                last_err = data
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_err = {"error": "exception", "text": [f"{type(exc).__name__}: {exc}"]}
            await asyncio.sleep(min(2**attempt, 8))
        return last_err if last_err is not None else {"error": "unknown", "text": [""]}


async def main(prompts: List[str], config: Dict[str, object]):
    semaphore = asyncio.Semaphore(CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SEC, connect=CONNECT_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            fetch(
                session,
                prompt,
                semaphore,
                str(config["url"]),
                headers=config.get("headers"),
                openrouter_model=config.get("openrouter_model"),
                temperature=float(config["temperature"]),
                max_tokens=int(config["max_tokens"]),
            )
            for prompt in prompts
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        sanitized = []
        for result in results:
            if isinstance(result, BaseException):
                sanitized.append({"error": "exception", "text": [f"{type(result).__name__}: {result}"]})
            else:
                sanitized.append(result)
        return sanitized


def _build_runtime_config() -> Dict[str, object]:
    config = load_judge_config()
    headers = None
    if config["openrouter_api_key"]:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {config['openrouter_api_key']}"}
        if config["openrouter_http_referer"]:
            headers["HTTP-Referer"] = str(config["openrouter_http_referer"])
        if config["openrouter_app_title"]:
            headers["X-Title"] = str(config["openrouter_app_title"])
        config["url"] = config["openrouter_base_url"]
        config["headers"] = headers
    else:
        if os.environ.get("NGROK") == "YES":
            config["url"] = os.environ.get("JUDGE_NGROK_URL", "").strip()
        else:
            host = str(config["host"]).strip()
            config["url"] = f"http://{host}:7999/generate" if host else ""
        config["headers"] = None

    if not config["url"]:
        raise RuntimeError(
            "LLM judge is not configured. Set JUDGE_OPENROUTER_API_KEY/OPENROUTER_API_KEY "
            "or provide JUDGE_HOST for the local judge service."
        )
    return config


def _append_judge_log(prompts: List[str], results: List[Dict[str, object]]) -> None:
    path = os.environ.get("JUDGE_LOG_PATH", "").strip()
    if not path:
        return
    log_dir = os.path.dirname(path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with open(path, "a", encoding="utf-8") as file:
        for prompt, result in zip(prompts, results):
            payload = {
                "time": timestamp,
                "prompt": prompt,
                "response": result.get("text", [""])[0] if isinstance(result, dict) else "",
                "error": result.get("error") if isinstance(result, dict) else None,
            }
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def batch_process(batch: List[str]) -> List[Dict[str, object]]:
    if not batch:
        return []
    config = _build_runtime_config()
    results = asyncio.run(main(batch, config))
    _append_judge_log(batch, results)
    return results


def _build_eval_batches(predicts: List[str], ground_truths: List[str], queries: List[str]):
    with open("./judge/judge_prompt.txt", "r", encoding="utf-8") as file:
        judge_prompt = file.read()

    evaluate_indices = []
    evaluate_batch = []
    for idx, (predict, ground_truth, query) in enumerate(zip(predicts, ground_truths, queries)):
        answer = extract_final_answer(predict)
        if not answer:
            continue
        evaluate_prompt = judge_prompt.replace("<question>", query).replace("<gt>", ground_truth).replace("<answer>", answer)
        evaluate_indices.append(idx)
        evaluate_batch.append(evaluate_prompt)
    return evaluate_indices, evaluate_batch


def compute_score(
    predicts: List[str],
    ground_truths: List[str],
    queries: List[str],
    penalties: List[str],
    format_weight: float = 0.1,
) -> List[Dict[str, float]]:
    scores = [{"overall": 0.0, "accuracy": 0.0} for _ in predicts]
    evaluate_indices, evaluate_batch = _build_eval_batches(predicts, ground_truths, queries)
    results = batch_process(evaluate_batch)

    for idx, result in enumerate(results):
        response = result.get("text", [""])[0] if isinstance(result, dict) else ""
        if extract_result(response):
            target_idx = evaluate_indices[idx]
            scores[target_idx]["overall"] = 1.0
            scores[target_idx]["accuracy"] = 1.0

    return scores


def compute_score_jc(
    predicts: List[str],
    ground_truths: List[str],
    queries: List[str],
    penalties: List[str],
    format_weight: float = 0.1,
) -> List[Dict[str, float]]:
    scores = compute_score(predicts, ground_truths, queries, penalties, format_weight=format_weight)
    for score, penalty in zip(scores, penalties):
        score["tool_success"] = 1.0 if penalty == 1 else 0.0
    return scores


def compute_score_double(
    predicts: List[str],
    ground_truths: List[str],
    queries: List[str],
    penalties: List[str],
    rollout_rounds: List[str],
    ids: List[str],
    format_weight: float = 0.1,
) -> List[Dict[str, float]]:
    selected = {}
    for idx, sample_id in enumerate(ids):
        if sample_id not in selected or str(rollout_rounds[idx]) == "1":
            selected[sample_id] = idx

    selected_indices = sorted(set(selected.values()))
    selected_predicts = [predicts[idx] for idx in selected_indices]
    selected_gts = [ground_truths[idx] for idx in selected_indices]
    selected_queries = [queries[idx] for idx in selected_indices]
    selected_penalties = [penalties[idx] for idx in selected_indices]
    selected_scores = compute_score(
        selected_predicts,
        selected_gts,
        selected_queries,
        selected_penalties,
        format_weight=format_weight,
    )
    score_by_idx = {idx: selected_scores[pos] for pos, idx in enumerate(selected_indices)}

    scores = []
    for idx, sample_id in enumerate(ids):
        selected_idx = selected[sample_id]
        score = dict(score_by_idx[selected_idx])
        score["ignore"] = 0.0
        scores.append(score)
    return scores
