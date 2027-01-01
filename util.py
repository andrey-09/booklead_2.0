# -*- coding: utf-8 -*-
import codecs
import datetime
import errno
import functools
import hashlib
import logging
from logging.handlers import RotatingFileHandler
import numpy as np
import os
import random
import re
import shutil
import sys
import time
import cv2
import requests
from bs4 import Tag
from requests import Response
from typing import Dict, Optional, Pattern, Union
import json


user_agents = [
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/60.0.3112.78 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/74.0.3729.169 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/60.0.3112.113 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/74.0.3729.157 Safari/537.36',
    'Mozilla/5.0 (Windows NT 5.1; rv:7.0.1) Gecko/20100101 Firefox/7.0.1',
    'Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/72.0.3626.121 Safari/537.36',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/44.0.2403.157 Safari/537.36',
    'Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:49.0) Gecko/20100101 Firefox/49.0',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36'
]


LOG_FILE = 'log.txt'
logging_set_up = False


def _setup_logging():
    time_format = '%Y-%m-%d %H:%M:%S'
    log_formatter = logging.Formatter("%(asctime)s %(levelname)-5.5s %(message)s", time_format)
    log_level = os.getenv('LOGLEVEL', 'INFO')
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    if root_logger.hasHandlers():
        # https://stackoverflow.com/questions/7173033/duplicate-log-output-when-using-python-logging-module
        root_logger.handlers.clear()

    file_handler = RotatingFileHandler(LOG_FILE, maxBytes=20 * 1024 * 1024, backupCount=2, encoding='utf-8')
    file_handler.setFormatter(log_formatter)
    root_logger.addHandler(file_handler)

    if os.getenv('LOGTOCONSOLE', '0') == '1':
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_formatter)
        root_logger.addHandler(console_handler)


def get_logger(name=None):
    global logging_set_up
    if not logging_set_up:
        _setup_logging()
        logging_set_up = True
    return logging.getLogger(name)


log = get_logger(__name__)


def perror(msg):
    """печать ошибки на экран, не может быть стёрто"""
    log.error(f'Ошибка отображена пользователю: {msg}')
    sys.stdout.write(f'\rОшибка: {msg}\n')


def ptext(msg):
    """печать обычного сообщения на экран, не может быть стёрто"""
    log.info(f'Сообщение отображено пользователю: {msg}')
    sys.stdout.write(f'\r{msg}\n')


show_progress = True  # при --cores > 1 строки прогресса идут только в log.txt


def progress(msg):
    """печать строки прогресса, стирает текущую строку"""
    if show_progress:
        sys.stdout.write(f'\r{msg}')
        sys.stdout.flush()
    else:
        log.info(msg)


def mkdirs_for_regular_file(filename: str):
    """Создаёт все необходимые директории чтобы можно было записать указанный файл"""
    dirname = os.path.dirname(filename)
    if not os.path.exists(dirname):
        try:
            os.makedirs(dirname)
        except OSError as e:  # Guard against race condition
            if e.errno != errno.EEXIST:
                raise
def Time_Processing(timedelta):
    """Чтоб время показывать
    """
    minutes, seconds = divmod(round(timedelta.total_seconds()), 60)
    return minutes, seconds

def Postprocess(results_prlDl, width, height, image_path):
    """
    Склеиваю плитки (номер, binary) в одну картинку и сохраняю в файл, например 00001.jpg
    Всё декодируется в памяти, без временных файлов
    """
    tiles = [None] * len(results_prlDl)
    for i, data in results_prlDl:
        tiles[i] = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    rows = [tiles[h * width:(h + 1) * width] for h in range(height)]
    image = cv2.vconcat([cv2.hconcat(row) for row in rows])
    # cv2.imwrite не работает с русскими путями, поэтому imencode
    ok, data = cv2.imencode('.jpg', image)
    if not ok:
        raise RuntimeError(f'не удалось собрать картинку {image_path}')
    with open(image_path, 'wb') as fh:
        fh.write(data)


def number_of_images(width, height):
    """
    получаю кол-во картинок по ширине и длине (возможно можно в одну строчку как-то:)
    """
    num_w=width//256
    if width%256!=0:
        num_w+=1
    num_h=height//256
    if height%256!=0:
        num_h+=1
    return int(num_w),int(num_h)  
    
def cut_bom(s: str):
    bom = codecs.BOM_UTF8.decode("utf-8")
    return s[len(bom):] if s.startswith(bom) else s


def to_float(s: str, fallback=0.0):
    try:
        return float(s)
    except ValueError:
        return fallback


def md5_hex(s: str) -> str:
    md5 = hashlib.md5()
    md5.update(s.encode('utf-8'))
    return md5.hexdigest()


def gwar_fix_json(s: str, a: bool = False) -> str:
    s = ' '.join(s.split())
    s = s.replace('"', "\'")
    s = s.replace("'", '"')
    if a:
        # https://stackoverflow.com/questions/50947760/how-to-fix-json-key-values-without-double-quotes
        s = re.sub(r"(\w+):", r'"\1":', s) #added r: https://stackoverflow.com/questions/50504500/deprecationwarning-invalid-escape-sequence-what-to-use-instead-of-d 
    json_s = json.loads(s)
    return json_s


def random_pause(target_pause: float):
    return random.uniform(
        target_pause - target_pause * 0.5,
        target_pause + target_pause * 0.5)


def select_one_required(root: Tag, selector: str) -> Tag:
    tag = root.select_one(selector)
    if not tag:
        raise Exception(f'Не найден элемент по пути {selector}')
    return tag


def select_one_text_required(root: Tag, selector: str):
    tag = root.select_one(selector)
    if not tag:
        raise Exception(f'Не найден элемент по пути {selector}')
    text = tag.text.strip()
    if not text:
        raise Exception(f'Не найден text у элемента по пути {selector}')
    return text


def select_one_text_optional(root: Tag, selector: str):
    tag = root.select_one(selector)
    if not tag:
        raise Exception(f'Не найден элемент по пути {selector}')
    text = tag.text if tag else ''
    return text.strip()


def select_one_attr_required(root: Tag, selector: str, attr_name: str):
    tag = root.select_one(selector)
    if not tag:
        raise Exception(f'Не найден элемент по пути {selector}')
    val: str = tag.get(attr_name)
    val = val.strip() if val else val
    if not val:
        raise Exception(f'Не найден аттрибут {attr_name} у элемента по пути {selector}')
    return val


def safe_file_name(value: str):
    if not value:
        return value
    value = re.sub(r'[^\w\s()\[\]{}.,-]+', ' ', value, flags=re.UNICODE)
    value = re.sub(r'[\s]+', ' ', value)
    value = value.strip(' \t.,')  # точка на конце запрещена в Windows
    return value


def pausable(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        bro: Browser = args[0]
        if bro.last_time_connected and bro.pause:
            pause = random_pause(bro.pause) - (datetime.datetime.now() - bro.last_time_connected).total_seconds()
        else:
            pause = 0
        if pause > 0:
            log.info(f'Сплю %.3f сек' % pause)
            time.sleep(pause)
        bro.last_time_connected = datetime.datetime.now()
        return func(*args, **kwargs)
    return wrapper


class Browser:

    def __init__(self, pause: float):
        self.pause = pause
        self.session = requests.Session()
        self.user_agent = random.choice(user_agents)
        self.last_time_connected: Optional[datetime.datetime] = None

    @staticmethod
    def _extract_challenge_cookie(response: Response) -> Optional[str]:
        content_type = response.headers.get('content-type', '')
        if 'text/html' not in content_type.lower():
            return None
        html = response.text
        if 'document.cookie' not in html or 'window.location.reload' not in html:
            return None
        match = re.search(r"document\.cookie\s*=\s*['\"]([^'\"]+)['\"]", html)
        if not match:
            return None
        cookie = match.group(1).split(';', 1)[0].strip()
        return cookie if '=' in cookie else None

    def _get(self, url: str, headers: Dict = None, **kwargs):
        response = self.session.get(url, headers=headers, **kwargs)
        seen_cookies = set()
        for _ in range(3):
            cookie = self._extract_challenge_cookie(response)
            if not cookie or cookie in seen_cookies:
                break
            seen_cookies.add(cookie)
            name, value = cookie.split('=', 1)
            log.info(f'Получена JS-проверка браузера, устанавливаю cookie {name}')
            self.session.cookies.set(name, value)
            response.close()
            response = self.session.get(url, headers=headers, **kwargs)
        return response

    @pausable
    def get_text(self, url: str, headers: Dict = None, content_type: str = None):
        headers = self._prepare_headers(headers)
        log.info(f'Запрашиваю GET {url}')
        log.info(f'Заголовки: {headers}')
        response = self._get(url, headers=headers)
        log.info(f'Ответ: {response.status_code} {response.reason}')
        log.info(f'Заголовки: {response.headers}')
        self._validate_response(response, url, content_type)
        return response.text

    @pausable
    def post_text(self, url: str, headers: Dict = None, data: Dict = None, content_type: str = None):
        headers = self._prepare_headers(headers)
        log.info(f'Запрашиваю POST {url}')
        log.info(f'Заголовки: {headers}')
        response = self.session.post(url, headers=headers, data=json.dumps(data))
        log.info(f'Ответ: {response.status_code} {response.reason}')
        log.info(f'Заголовки: {response.headers}')
        self._validate_response(response, url, content_type)
        return response.text

    @pausable
    def download(self, url: str,
                 fpath: str,
                 headers: Dict = None,
                 content_type: Union[str, Pattern] = None,
                 skip_if_file_exists=False):
        progress(f' - Скачиваю {url}')
        if skip_if_file_exists and os.path.exists(fpath) and os.stat(fpath).st_size > 0:
            log.info(f'Пропускаю скачанный файл: {fpath}')
            self.last_time_connected = None
            return
        headers = self._prepare_headers(headers)
        log.info(f'Запрашиваю GET {url}')
        log.info(f'Заголовки: {headers}')
        response = self._get(url, stream=True, headers=headers)
        log.info(f'Ответ: {response.status_code} {response.reason}')
        log.info(f'Заголовки: {response.headers}')
        self._validate_response(response, url, content_type)
        mkdirs_for_regular_file(fpath)
        # через временный файл: оборванная загрузка не будет принята за готовую
        response.raw.decode_content = True
        with open(fpath + '.part', 'wb') as fd:
            shutil.copyfileobj(response.raw, fd)
        os.replace(fpath + '.part', fpath)
        length = os.stat(fpath).st_size
        ptext(f' - Сохранено в файл {fpath} ({length} байт)')

    def _prepare_headers(self, additional_headers: Dict):
        headers = additional_headers if additional_headers else {}
        headers.update({'User-Agent': self.user_agent})
        return headers

    def _validate_response(self, response: Response, url, expected_ct: Union[str, Pattern]):
        if not response.ok:
            raise Exception(f'Не удалось скачать файл {url} - {response.status_code} {response.reason}')
        if expected_ct:
            actual_ct: str = response.headers.get('content-type')
            if actual_ct:
                if isinstance(expected_ct, Pattern):
                    if not expected_ct.match(actual_ct):
                        perror(f'Некорректный content-type {actual_ct} по адресу {url}')
                else:
                    if actual_ct != expected_ct:
                        perror(f'Некорректный content-type {actual_ct} по адресу {url}')
