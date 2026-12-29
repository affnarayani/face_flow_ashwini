import os
import sys
import json
import urllib.request
import urllib.error
from urllib.parse import urlencode
from pathlib import Path

from dotenv import load_dotenv

from common.config_loader import get

load_dotenv()

IMAGE_DIR = Path("image")
IMAGE_DIR.mkdir(exist_ok=True)
POST_FILE = Path("json/post.json")
TOPICS_FILE = Path("json/ashwini_fb_topics.json")

GEMINI_MODEL = "gemini-3.5-flash-lite"
IMAGE_API_URL = "https://bing-works.onrender.com/generate"
ASPECT = "square"
MAX_CHAR = 1800
POLICY_MAX_RETRIES = 5


def load_env_file(path=".env"):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def char_count(text: str) -> int:
    return len(text)


def is_under_char_limit(text: str, limit: int = MAX_CHAR) -> bool:
    return char_count(text) <= limit


def build_base_prompt(post_title: str, post_keywords: list) -> str:
    keywords = ", ".join(post_keywords) if post_keywords else ""
    return (
        f"Create a high-quality hero image for a Facebook post. Title: {post_title}. "
        f"Aspect ratio 1:1 (square). The image must be engaging and visually appealing. "
        f"The core idea must revolve around these keywords: {keywords}. "
        f"Output only the final image directly, with no text overlay."
    )


def call_image_api(prompt: str, aspect: str, api_key: str):
    params = {"prompt": prompt, "aspect": aspect, "x_api_key": api_key}
    url = IMAGE_API_URL + "?" + urlencode(params)
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, body
    except urllib.error.URLError as e:
        print(f"[ERROR] URL error: {e}", flush=True)
        return None, str(e)


def parse_image_response(body: str):
    try:
        data = json.loads(body)
        images = data.get("images", []) if isinstance(data, dict) else []
        return data, images
    except Exception as e:
        print(f"[WARNING] Could not parse image API response: {e}", flush=True)
        return {}, []


def is_policy_rejected(status, body: str) -> bool:
    return status == 400 and "Prompt rejected for content policy" in body


def gemini_rewrite_prompt(gemini_key: str, prompt: str, failed_prompts: list, char_limit: int) -> str:
    from google import genai

    client = genai.Client(api_key=gemini_key)
    failed_ref = ""
    if failed_prompts:
        failed_ref = (
            "\n\nReference - the following prompts did NOT work or hit policy issues. "
            "Do NOT generate similar prompts:\n"
            + "\n".join(f"- {p}" for p in failed_prompts)
        )
    instruction = (
        f"Rewrite the following image generation prompt so it is compliant with Bing image generation content policy. "
        f"Make it safe, acceptable, and free of any policy-violating content. "
        f"The rewritten prompt must be under {char_limit} characters. "
        f"Return ONLY the rewritten prompt text, no markdown, no explanation, no code block, no quotes.\n\n"
        f"Original prompt: {prompt}{failed_ref}"
    )
    response = client.models.generate_content(model=GEMINI_MODEL, contents=[instruction])
    text = (response.text or "").strip()
    text = text.strip("`").strip()
    if text.startswith("python"):
        text = text[len("python"):].strip()
    return text


def enforce_char_limit_via_gemini(gemini_key: str, prompt: str) -> str:
    current = prompt
    while not is_under_char_limit(current, MAX_CHAR):
        print(
            f"[STEP] Prompt exceeds {MAX_CHAR} chars (current {char_count(current)}). Rewriting via Gemini...",
            flush=True,
        )
        current = gemini_rewrite_prompt(gemini_key, current, [], MAX_CHAR)
        if not current:
            raise RuntimeError("Gemini returned empty prompt during character limit rewrite")
    return current


def can_run_image_script():
    print("[STEP] Checking status in json/ashwini_fb_topics.json...", flush=True)
    topics_file = Path("json/ashwini_fb_topics.json")
    if not topics_file.exists():
        print("[INFO] 'json/ashwini_fb_topics.json' not found. Execution stopped.", flush=True)
        return False, None

    try:
        with topics_file.open("r", encoding="utf-8") as f:
            topics = json.load(f)
    except Exception as e:
        print(f"[ERROR] Error reading topics file: {e}.", flush=True)
        return False, None

    if not topics or not isinstance(topics, list):
        print("[INFO] Topics list is empty.", flush=True)
        return False, None

    last_processed_item = None
    for item in topics:
        if isinstance(item, dict) and "content_generated" in item:
            last_processed_item = item

    if last_processed_item is None:
        print("[INFO] No processed entry found.", flush=True)
        return False, None

    cg = last_processed_item.get("content_generated") is True
    ig = last_processed_item.get("image_generated") is True

    if cg and not ig:
        print(
            f"[OK] Last post '{last_processed_item.get('topic')}' validation clear! Running Image Generation.",
            flush=True,
        )
        return True, last_processed_item.get("topic")
    else:
        print(
            f"[INFO] Script halted! Condition did not match: content_generated={cg}, image_generated={ig}.",
            flush=True,
        )
        return False, None


def update_image_status_in_json(topic_text: str):
    print("[STEP] Updating image status in json/ashwini_fb_topics.json...", flush=True)
    topics_file = Path("json/ashwini_fb_topics.json")
    if not topics_file.exists():
        return

    with topics_file.open("r", encoding="utf-8") as f:
        topics = json.load(f)

    for item in topics:
        if item.get("topic") == topic_text:
            item["image_generated"] = True
            break

    with topics_file.open("w", encoding="utf-8") as f:
        json.dump(topics, f, indent=4, ensure_ascii=False)
    print("[OK] Image status successfully updated (image_generated=True) in json/ashwini_fb_topics.json", flush=True)


def run():
    print("[START] Image generation script started", flush=True)

    can_run, topic = can_run_image_script()
    if not can_run:
        print("[INFO] Pre-conditions not met. Exiting script gracefully...", flush=True)
        sys.exit(0)

    if not POST_FILE.exists():
        print("[ERROR] 'json/post.json' file not found.", flush=True)
        sys.exit(1)

    with POST_FILE.open("r", encoding="utf-8") as f:
        post_data = json.load(f)

    post_title = post_data.get("title", topic)
    post_keywords = post_data.get("keywords", [])
    print(f"[OK] Post Title extracted: {post_title}", flush=True)
    print(f"[OK] Post Keywords extracted: {post_keywords}", flush=True)

    load_env_file()
    api_key = os.getenv("API_KEY")
    if not api_key:
        print("API_KEY not found in .env", flush=True)
        sys.exit(1)

    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        print("GEMINI_API_KEY not found in .env", flush=True)
        sys.exit(1)

    base_prompt = build_base_prompt(post_title, post_keywords)
    print(f"[STEP] Base prompt ({char_count(base_prompt)} chars): {base_prompt}", flush=True)

    prompt = enforce_char_limit_via_gemini(gemini_key, base_prompt)
    print(f"[OK] Final prompt ({char_count(prompt)} chars): {prompt}", flush=True)

    failed_prompts = []
    success = False
    response_body = ""

    for attempt in range(1, POLICY_MAX_RETRIES + 1):
        print(f"[STEP] Calling image generation API (attempt {attempt}/{POLICY_MAX_RETRIES})...", flush=True)
        status, body = call_image_api(prompt, ASPECT, api_key)
        response_body = body or ""
        print(f"[API] status={status}", flush=True)

        if status == 200:
            success = True
            break

        if is_policy_rejected(status, response_body):
            print("[WARNING] Prompt rejected for content policy. Rewriting via Gemini...", flush=True)
            failed_prompts.append(prompt)
            prompt = gemini_rewrite_prompt(gemini_key, prompt, failed_prompts, MAX_CHAR)
            prompt = enforce_char_limit_via_gemini(gemini_key, prompt)
            print(f"[STEP] Rewritten prompt ({char_count(prompt)} chars): {prompt}", flush=True)
            continue

        print(f"[ERROR] Image API returned status {status}: {response_body}", flush=True)
        sys.exit(1)

    if not success:
        print("[ERROR] Max retries reached. Image generation failed due to policy rejections.", flush=True)
        sys.exit(1)

    data, images = parse_image_response(response_body)
    if not images:
        print("[ERROR] No images returned by API.", flush=True)
        sys.exit(1)

    image_url = images[0].get("url") if isinstance(images[0], dict) else None
    if not image_url:
        print("[ERROR] No image URL in response.", flush=True)
        sys.exit(1)

    try:
        req = urllib.request.Request(image_url)
        with urllib.request.urlopen(req, timeout=180) as resp:
            img_data = resp.read()
        local_filename = IMAGE_DIR / "image.png"
        with open(local_filename, "wb") as f:
            f.write(img_data)
        print(f"✅ Image downloaded successfully: {local_filename}", flush=True)
    except Exception as e:
        print(f"[ERROR] Failed to download image: {e}", flush=True)
        sys.exit(1)

    update_image_status_in_json(topic)
    print("[DONE] Image generation finished.", flush=True)


if __name__ == "__main__":
    run()
