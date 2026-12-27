"""Generate and run one SQLite query on the fictional college club database."""
from pathlib import Path
import re
import sqlite3
import sys

import os

if __name__ == '__main__':
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent
BASE = 'Qwen/Qwen2.5-Coder-1.5B-Instruct'
ADAPTER = ROOT / 'spider_qlora_adapter'
DEFAULT = 'Which students are members of the Robotics club?'

def load_model(adapter=ADAPTER):
    if not torch.cuda.is_available():
        raise RuntimeError('Use the CUDA Python kernel. On this PC run py -3.14 demo.py')
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=config,
        device_map={'': 0}, dtype=torch.float16)
    return PeftModel.from_pretrained(base, str(adapter)).eval(), AutoTokenizer.from_pretrained(str(adapter))


def clean_sql(text):
    text = text.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        text = text.split(fence, 2)[1]
        text = re.sub(r'^sql\s*', '', text, count=1, flags=re.IGNORECASE).strip()
    text = re.sub(r'^SQL:\s*', '', text, count=1, flags=re.IGNORECASE)
    if not re.match(r'^(SELECT|WITH)\b', text, flags=re.IGNORECASE):
        raise sqlite3.OperationalError('Expected a SQL query at the start of the continuation')
    for index, char in enumerate(text):
        if char == ';' and sqlite3.complete_statement(text[:index + 1]):
            return text[:index + 1]
    return text.strip()

SETUP = '''
CREATE TABLE members (member_id INTEGER, name TEXT, year INTEGER);
CREATE TABLE clubs (club_id INTEGER, club_name TEXT);
CREATE TABLE memberships (member_id INTEGER, club_id INTEGER);
INSERT INTO members VALUES (1, 'Asha', 2), (2, 'Ravi', 3), (3, 'Mina', 1);
INSERT INTO clubs VALUES (10, 'Robotics'), (20, 'Drama');
INSERT INTO memberships VALUES (1, 10), (2, 10), (3, 20);
'''
live_schema = '''
CREATE TABLE "members" ("member_id", "name", "year");
CREATE TABLE "clubs" ("club_id", "club_name");
CREATE TABLE "memberships" ("member_id", "club_id");
'''

def ask(model, tokenizer, question=DEFAULT):
    prompt = 'You generate valid SQLite SQL. Return only one SQL query.\n\nSchema:\n' + live_schema + '\nQuestion: ' + question + '\nSQL:'
    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    sql = clean_sql(raw)
    db = sqlite3.connect(':memory:')
    try:
        db.executescript(SETUP)
        db.execute('PRAGMA query_only = ON')
        db.set_progress_handler(lambda: 1, 1000000)
        cursor = db.execute(sql)
        return sql, [c[0] for c in cursor.description], cursor.fetchmany(100)
    except sqlite3.Error as error:
        raise sqlite3.OperationalError(f'{error} in {sql}') from error
    finally:
        db.close()


if __name__ == '__main__':
    question = ' '.join(sys.argv[1:]) or DEFAULT
    print(question)
    try:
        sql, columns, rows = ask(*load_model(), question)
    except sqlite3.Error as error:
        sys.exit(f'Could not execute the generated query. {error}')
    print(sql, '', ' | '.join(columns), sep='\n')
    for row in rows:
        print(' | '.join(map(str, row)))
    print(f'{len(rows)} row(s) shown, limit 100')
