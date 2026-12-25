#!/usr/bin/env python3
# sushi-test: tier=tool
"""Hy4.1-Flash OCR checkpoint probe against a running server (optional SUSHI_API_KEY)."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import urllib.request


PROMPT = 'Read the grid row by row, left to right. Output only the numbers separated by spaces, one line per row.'


def image(data):
    url = 'data:image/png;base64,' + base64.b64encode(data).decode()
    return {'type': 'image_url', 'image_url': {'url': url}}


def text(value):
    return {'type': 'text', 'text': value}


def probe(args, content):
    body = dict(model=args.model, temperature=0, reasoning_effort='off', max_tokens=512,
                messages=[dict(role='user', content=content)])
    headers = {'Content-Type': 'application/json'}
    if key := os.getenv('SUSHI_API_KEY'):
        headers['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(args.url.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)['choices'][0]['message']['content']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Hy4.1-Flash')
    parser.add_argument('--url', default=os.getenv('SUSHI_URL', 'http://127.0.0.1:12345'))
    args = parser.parse_args()
    grid = image(Path(__file__).with_name('y12.png').read_bytes())
    red = image(base64.b64decode(
        'iVBORw0KGgoAAAANSUhEUgAAAIAAAACAAQMAAAD58POIAAAABlBMVEX/AAAAAABBoxIDAAAAGUlEQVR4nGNgGAWjYBSMglEwCkbBKKAvAAAIgAABVbZk+AAAAABJRU5ErkJggg=='))
    cases = {
        'grid': [grid, text(PROMPT)],
        'mixed': [text('Ignore this color swatch:'), red, text('Use this table:'), grid, text(PROMPT)],
    }
    failures = []
    for name, content in cases.items():
        answer = probe(args, content)
        # A repeated row is impossible; tolerate individual digit substitutions.
        rows = [re.findall(r'\d+', line) for line in (answer or '').splitlines() if line.strip()]
        if len(rows) != 8 or any(len(row) != 6 for row in rows) or len(set(map(tuple, rows))) != 8:
            failures.append(f'{name}: expected eight distinct six-cell rows, got:\n{answer}')
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__ == '__main__':
    main()
