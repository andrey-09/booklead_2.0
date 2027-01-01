# -*- coding: utf-8 -*-
import argparse
import json
import os
import re
import urllib.parse
import asyncio
from aiohttp import ClientSession, ClientTimeout, ClientError
import datetime
import glob
import threading
import time
import numpy as np
#import nest_asyncio #used for debugging
import util
from util import number_of_images, Postprocess, Time_Processing
import cv2
import img2pdf
from bs4 import BeautifulSoup
from util import get_logger
from util import md5_hex, to_float, cut_bom, perror, progress, ptext, safe_file_name, Browser, select_one_text_optional
from util import select_one_text_required, select_one_attr_required, gwar_fix_json,mkdirs_for_regular_file
log = get_logger(__name__)

BOOK_DIR = 'books'

eshplDl_params = {
    'quality': 8,
    'ext': 'jpg'
}

prlDl_params = {
    'ext': 'jpg' }

CONCURRENCY = 4         # prlib.ru: одновременных запросов плиток на одно ядро
ESHPL_CONCURRENCY = 10  # ГПИБ: одновременных запросов страниц на одно ядро
ATTEMPTS = 5            # попыток на одну плитку/страницу
RETRY_DELAY = 2  # первая пауза перед повтором, секунды

headers_pr1 = {
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
    'Accept-Language': 'en-US,en;q=0.9',
    'Cache-Control': 'max-age=0',
    'Connection': 'keep-alive',
    'If-Modified-Since': 'Tue, 20 Dec 2016 02:17:59 GMT',
    'Sec-Fetch-Dest': 'document',
    'Sec-Fetch-Mode': 'navigate',
    'Sec-Fetch-Site': 'none',
    'Sec-Fetch-User': '?1',
    'Upgrade-Insecure-Requests': '1',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36',
    'dnt': '1',
    'sec-ch-ua': '"Chromium";v="136", "Google Chrome";v="136", "Not.A/Brand";v="99"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"Windows"',
    'sec-gpc': '1',
}

local = threading.local()     # у каждого потока свой Browser
stop_event = threading.Event()  # Ctrl+C или превышен --max_size
list_lock = threading.Lock()


class Stopped(Exception):
    pass


def check_stop():
    if stop_event.is_set():
        raise Stopped('загрузка остановлена')


def folder_name(title, url):
    """Название + номер книги из урла: тома с одинаковым названием не смешиваются,
    длинные названия обрезаются"""
    parts = urllib.parse.urlsplit(url)
    book_id = safe_file_name((parts.query or parts.path).rstrip('/').split('/')[-1])[-40:]
    return f'{title[:100].strip(" .,")} {book_id or md5_hex(url)[:8]}'


def makePdf(pdf_path, img_folder, img_ext):
    img_list = []
    for r, _, ff in os.walk(img_folder):
        for fname in ff:
            if fname.endswith(f'.{img_ext}'):
                img_list.append(os.path.join(r, fname))
    img_list.sort()
    pdf = img2pdf.convert(img_list)
    with open(pdf_path, "wb") as fd:
        fd.write(pdf)


def saveImage(url, img_id, folder, ext, referer):
    image_short = '%05d.%s' % (img_id, ext)
    image_path = os.path.join(BOOK_DIR, folder, image_short)
    headers = {'Referer': referer}
    expected_ct = re.compile('image/')
    check_stop()
    local.bro.download(url, image_path, headers, content_type=expected_ct, skip_if_file_exists=True)

async def fetch_image(session, url, i, sem, what='плитка'):
    """ Не добавляйте в util.py, у меня тогда asyncio не работал (может баг на моей стороне)
    скачиваю одну картинку по url, при сбое повторяю; возвращаю (номер, binary)
    """
    for attempt in range(1, ATTEMPTS + 1):
        check_stop()
        try:
            async with sem:
                async with session.get(url) as response:
                    response.raise_for_status()
                    data = await response.read()
                    # сайт может прислать JS-проверку браузера вместо картинки
                    match = re.search(rb"document\.cookie\s*=\s*['\"]([^'\";]+)", data[:5000])
                    if match and b'=' in match.group(1):
                        name, value = match.group(1).decode().split('=', 1)
                        session.cookie_jar.update_cookies({name: value}, response.url)
            # проверяю, что пришла картинка, а не пустой ответ или страница с ошибкой
            if not data or cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError(f'ответ не является картинкой (HTTP {response.status}, {len(data)} байт)')
            return i, data
        except (ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
            reason = f'{type(e).__name__}: {e}'
            if attempt == ATTEMPTS:
                raise RuntimeError(f'{what} {i} не скачана после {ATTEMPTS} попыток ({reason}) {url}') from e
            delay = RETRY_DELAY * 2 ** (attempt - 1)  # 2, 4, 8, 16 секунд
            log.warning(f'{what} {i}, попытка {attempt}/{ATTEMPTS}: {reason}. Повтор через {delay} с')
            await asyncio.sleep(delay)


async def async_images(session, url, num, sem):
    """Скачиваю все плитки страницы; результат в том же порядке, что и номера плиток"""
    tasks = [asyncio.ensure_future(fetch_image(session, url.format(i), i, sem)) for i in range(num)]
    try:
        return await asyncio.gather(*tasks)
    finally:  # при ошибке останавливаю остальные загрузки
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def download_pages(book, pages, title, referer):
    """Все страницы книги через одну сессию; готовые страницы пропускаются"""
    ext = prlDl_params['ext']
    # If-Modified-Since убран: с ним сервер может ответить 304 без картинки
    headers = {k: v for k, v in headers_pr1.items() if k != 'If-Modified-Since'}
    headers.update({'Referer': referer, 'User-Agent': local.bro.user_agent})
    timeout = ClientTimeout(total=180, connect=45, sock_read=120)
    sem = asyncio.Semaphore(CONCURRENCY)
    num_of_pages_down = 0  # for the time prediction
    start = datetime.datetime.now()  # for the time prediction

    async with ClientSession(headers=headers, timeout=timeout, trust_env=True,
                             cookies=local.bro.session.cookies.get_dict()) as session:
        for idx, page in enumerate(pages):
            img_url = 'https://content.prlib.ru/fcgi-bin/iipsrv.fcgi?FIF={}/{}&JTL={},'.format(
                book['imageDir'], page['f'], page['m']) #поменял здесь немного вид урл, так как по частям качаю
            # брал урл отсюда: https://iipimage.sourceforge.io/documentation/protocol
            img_url += "{}"
            width, height = number_of_images(page["d"][-1]['w'], page["d"][-1]['h'])

            image_short = '%05d.%s' % (idx+1, ext)
            image_path = os.path.join(BOOK_DIR, title, image_short)

            if os.path.exists(image_path) and os.stat(image_path).st_size > 0:
                log.info(f'Пропускаю скачанный файл: {image_path}')
                progress(f'  Прогресс: {idx + 1} из {len(pages)} стр. ')
                continue

            mkdirs_for_regular_file(image_path)
            try:
                results = await async_images(session, img_url, width*height, sem)
            except RuntimeError as e:
                raise RuntimeError(f'Страница {idx + 1} из {len(pages)}: {e}. Готовые страницы сохранены, '
                                   f'запустите ту же команду ещё раз.') from e

            # просессить все данные и в конце вывести картинку
            # через временный файл, чтобы не оставить обрезанную страницу
            Postprocess(results, width, height, image_path + '.part')
            os.replace(image_path + '.part', image_path)

            # Time Formatting/Prediction:
            prog = datetime.datetime.now()-start
            num_of_pages_down += 1
            left = prog/num_of_pages_down*(len(pages)-(idx+1)) #based on the values before prediction
            minutes, seconds = Time_Processing(left)
            past_min, past_sec = Time_Processing(prog)
            progress(f'  Прогресс: {idx + 1} из {len(pages)} стр. | Прошло (мин:сек): {past_min}:{past_sec:02d} ;Осталось: {minutes}:{seconds:02d} ')


async def download_eshpl_pages(jobs, total, referer):
    """Страницы ГПИБ качаются параллельно; jobs: список (номер, url, путь)"""
    headers = {'Referer': referer, 'User-Agent': local.bro.user_agent}
    timeout = ClientTimeout(total=300, connect=45, sock_read=120)
    pause = local.bro.pause
    sem = asyncio.Semaphore(1 if pause else ESHPL_CONCURRENCY)  # с --pause строго по одной
    done = total - len(jobs)
    start = datetime.datetime.now()

    async with ClientSession(headers=headers, timeout=timeout, trust_env=True,
                             cookies=local.bro.session.cookies.get_dict()) as session:
        async def one(num, img_url, image_path):
            nonlocal done
            if pause:
                await asyncio.sleep(pause)
            _, data = await fetch_image(session, img_url, num, sem, what='страница')
            with open(image_path + '.part', 'wb') as fd:
                fd.write(data)
            os.replace(image_path + '.part', image_path)
            done += 1
            past_min, past_sec = Time_Processing(datetime.datetime.now() - start)
            progress(f'  Прогресс: {done} из {total} стр. | Прошло (мин:сек): {past_min}:{past_sec:02d} ')

        # ошибка на одной странице не отменяет остальные
        results = await asyncio.gather(*(one(*job) for job in jobs), return_exceptions=True)

    check_stop()
    errors = [r for r in results if isinstance(r, BaseException)]
    if errors:
        raise RuntimeError(f'Не скачано страниц: {len(errors)} из {total} ({errors[0]}). Готовые сохранены, '
                           f'запустите ту же команду ещё раз.')


def eshplDl(url):
    ext = eshplDl_params['ext']
    quality = eshplDl_params['quality']
    domain = urllib.parse.urlsplit(url).netloc

    html_text = local.bro.get_text(url)

    soup = BeautifulSoup(html_text, 'html.parser')
    title = select_one_text_optional(soup, 'title') or md5_hex(url)
    title = folder_name(safe_file_name(title), url)

    book_json = None
    for script in soup.find_all('script'):
        st = str(script)
        if 'initDocview' in st:
            book_json = json.loads(st[st.find('{"'): st.find(')')])
    if not book_json:
        raise Exception('На странице не найден список страниц книги (initDocview)')
    ptext(f' Каталог для загрузки: {title}')
    pages = book_json['pages']

    jobs = []
    for idx, page in enumerate(pages):
        image_path = os.path.join(BOOK_DIR, title, '%05d.%s' % (idx + 1, ext))
        if os.path.exists(image_path) and os.stat(image_path).st_size > 0:
            log.info(f'Пропускаю скачанный файл: {image_path}')
            continue
        mkdirs_for_regular_file(image_path)
        jobs.append((idx + 1, f'http://{domain}/pages/{page["id"]}/zooms/{quality}', image_path))
    if jobs:
        asyncio.run(download_eshpl_pages(jobs, len(pages), url))
    return title, ext


def prlDl(url):
    """
    Президентская библиотека имени Б.Н. Ельцина
    Формат - серия изображений
    Пример урла книги (HTML) - https://www.prlib.ru/item/420931
    """
    ext = prlDl_params['ext']
    html_text = local.bro.get_text(url)
    soup = BeautifulSoup(html_text, 'html.parser')
    title = select_one_text_optional(soup, 'h1') or md5_hex(url)
    title = folder_name(safe_file_name(title), url)
    ptext(f'Каталог для загрузки: {title}')
    
    for script in soup.find_all('script'): #findAll deprecated
        st = str(script)
        if 'jQuery.extend' in st:
            book_json = json.loads(st[st.find('{"'): st.find(');')])
            if "item" in url.split("prlib.ru/")[1]:   #case for https://www.prlib.ru/item/*** 
                book = book_json['diva']['1']['options']
            elif "node" in url.split("prlib.ru/")[1]:     #case for https://www.prlib.ru/node/***
                book = book_json['diva']['settings']
    json_text = local.bro.get_text(book['objectData'])
    book_data = json.loads(json_text)
    pages = book_data['pgs']
    asyncio.run(download_pages(book, pages, title, url))
    return title, ext


def unatlib_download(url):
    """
    Национальная электронная библиотека Удмуртской республики
    Формат - PDF
    Пример урла книги (HTML) - https://elibrary.unatlib.ru/handle/123456789/18116
    Пример урла книги (PDF) - https://elibrary.unatlib.ru/bitstream/handle/123456789/18116/uiiyl_book_075.pdf
    Реферером должен быть https://elibrary.unatlib.ru/build/pdf.worker.js
    """
    html_text = local.bro.get_text(url)
    soup = BeautifulSoup(html_text, 'html.parser')
    title = select_one_text_required(soup, 'title') or md5_hex(url)
    title = folder_name(safe_file_name(title), url)
    pdf_url = None
    pdf_href = None
    meta_pdf = soup.select_one('meta[name="citation_pdf_url"]')
    if meta_pdf and meta_pdf.get('content'):
        pdf_href = meta_pdf['content']
    if not pdf_href:
        link_pdf = soup.select_one('link[rel="item"][type="application/pdf"]')
        if link_pdf and link_pdf.get('href'):
            pdf_href = link_pdf['href']
    if pdf_href:
        match = re.search(r'/bitstreams/([^/?"#]+)', pdf_href)
        if match:
            # DSpace 7+: страница /bitstreams/<uuid>/download отдаёт SPA, сам файл берём через REST API
            pdf_url = f'https://apielib.unatlib.ru/server/api/core/bitstreams/{match.group(1)}/content'
        else:
            pdf_url = urllib.parse.urljoin(url, pdf_href)
    else:
        pdf_href = select_one_attr_required(soup, '#dsview', 'href')
        pdf_url = f'https://elibrary.unatlib.ru{pdf_href}'
    headers = {'Referer': 'https://elibrary.unatlib.ru/build/pdf.worker.js'}
    pdf_file = os.path.join(BOOK_DIR, f'{title}.pdf')
    local.bro.download(pdf_url, pdf_file, headers, content_type=re.compile('application/pdf'), skip_if_file_exists=True)
    return True  # PDF уже готов, больше ничего делать не нужно


def gwarDL(url): 
    """
    Первая мировая война 1914-1918 - Информационный портал
    Формат - серия изображений/PDF
    Пример урла type 1 (HTML) - https://gwar.mil.ru/heroes/document/50000001/
    Пример урла type 2 (HTML) - https://gwar.mil.ru/documents/view/?id=88000899 или https://gwar.mil.ru/documents/view/88009650/
    Пример урла type 3 (PDF) - https://gwar.mil.ru/books/105501406
    """
    ext = 'jpg' # пока так
    json_url = ''
    request_data = {}

    html_text = local.bro.get_text(url)
    soup = BeautifulSoup(html_text, 'html.parser')

    title = select_one_text_required(soup, 'title') or md5_hex(url)
    title = safe_file_name(title)[:100].strip(' .,')

    for script in soup.findAll('script'):
        st = str(script)
        if 'var parentId' in st: # type 1
            page_json = st[st.find('{'): st.find(';\n</')]
            page_json_fix = gwar_fix_json(page_json, True)
            book_id = page_json_fix['id']
            boxes_id = page_json_fix['documents_pages']['deals_boxes_id']

            request_data = {
                "indices": ["gwar"],
                "entities": ["stranitsa"],
                "queryFields": {
                    "deal_box_id": boxes_id
                    },
                "from": 0,
                "size": 3000,
                "builderType": "HeroesStranitsa"
                }
            
            json_url = 'https://gwar.mil.ru/gt_data/?builder=HeroesStranitsa'
        elif 'var documentjs' in st: # type 2
            page_json = st[st.find('{\''): st.find('</script>')]
            page_json_fix = gwar_fix_json(page_json)
            book_id = page_json_fix['id']

            if (page_json_fix['hits']['hits'][0]['_type'] == 'document'):
                query_fields = {
                    "document_id": book_id,
                    }
            elif (page_json_fix['hits']['hits'][0]['_type'] == 'deal'):
                query_fields = {
                    "document_id": book_id,
                    "deal_box_id": book_id
                    }

            request_data = {
                "indices": "gwar_document",
                "entities": "document_image",
                "queryFields": query_fields,
                "from": 0,
                "size": 10000,
                "builderType": "DocumentView"
                }

            json_url = 'https://gwar.mil.ru/gt_data/?builder=DocumentView'
        elif 'window.$.fn.initDetailBook();' in st: # type 3
            for item in soup.find_all(attrs={"data-id": True}):
                pdf_href = item['data-id']
                pdf_url = f'https://cdn.gwar.mil.ru/bookload/{pdf_href}.pdf'
                headers = {'Referer': url}
                pdf_file = os.path.join(BOOK_DIR, f'{title}.pdf')
                local.bro.download(pdf_url, pdf_file, headers, skip_if_file_exists=True)
            return True  # PDF уже готов, больше ничего делать не нужно

    book_dir = '{}_{}'.format(book_id, title)[:100].strip(' .,')

    ptext(f' Каталог для загрузки: {book_dir}')
    request_headers = {'referer': url}

    json_text = local.bro.post_text(json_url, request_headers, request_data)
    book_data = json.loads(json_text)
    pages = book_data['hits']['hits']
    for idx, page in enumerate(pages):
        if (page['_type'] == 'document_image'):
            image_url = page['_source']['path']
        elif (page['_type'] == 'stranitsa'):
            image_url = page['_source']['obraz_s_oblastyami']

        if (image_url.find('<i src="') >= 0):
            regexp = re.compile(r'<i src="(\S*?)"')
            if regexp.findall(image_url): 
                image_url = regexp.findall(image_url)[0]

        img_url = 'https://cdn.gwar.mil.ru/imagesfww/{}'.format( # либо ...ru/imageloadfull/
            image_url)
        saveImage(img_url, idx + 1, book_dir, ext, 'https://gwar.mil.ru/')
        progress(f'  Прогресс: {idx + 1} из {len(pages)} стр.')
    return book_dir, ext


domains = {
    'elib.shpl.ru': eshplDl,
    'docs.historyrussia.org': eshplDl,
    'prlib.ru': prlDl,
    'www.prlib.ru': prlDl,
    'elibrary.unatlib.ru': unatlib_download,
    'gwar.mil.ru': gwarDL
}


def download_book(url):
    try:
        log.info(f'Скачиваю книгу {url}')
        host = urllib.parse.urlsplit(url)
        if not host.hostname:
            perror(f'Некорректный урл: {url}')
            return None
        site_downloader = domains.get(host.hostname)
        if not site_downloader:
            perror(f'Домен {host.hostname} не поддерживается')
            return None
        ptext(f'Cсылка: {url}')
        return site_downloader(url)
    except Stopped:
        return None
    except Exception as e:
        log.exception('Перехвачена ошибка в download_book')
        perror(e)
        return None


def collect_urls():
    urls = []
    if args.url:
        urls.append(args.url)
    if args.list:
        with open(args.list, encoding='utf-8-sig') as fp:
            urls.extend([line.strip() for line in fp])
    return list(
        filter(lambda x: not x.startswith('#'),
               filter(bool,
                      map(lambda x: cut_bom(x).strip(), urls))))


def save_list(path, urls):
    with open(path, 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(urls))


def read_saved_urls():
    urls = []
    for path in sorted(glob.glob('urls_*.txt')):
        with open(path, encoding='utf-8') as fp:
            urls.extend(line.strip() for line in fp if line.strip())
    return urls


def folder_size_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:  # временный файл уже переименован другим потоком
                pass
    return total / 2 ** 30


def process_book(url):
    """True, если книга (и PDF, если просили) готова"""
    load = download_book(url)
    if not load:
        return False
    if load is not True and args.pdf.lower() in ['y', 'yes']:
        progress('  Создание PDF...')
        title, img_ext = load
        pdf_path = os.path.join(BOOK_DIR, f'{title}.pdf')
        try:
            makePdf(pdf_path, os.path.join(BOOK_DIR, title), img_ext)
        except Exception as e:
            log.exception('Ошибка при создании PDF')
            perror(e)
            return False
        ptext(f' - Файл сохранён: {pdf_path}')
    return True


def worker(num, urls, pause):
    """Один поток: свой список книг, свой Browser. В urls_N.txt остаются только нескачанные"""
    local.bro = Browser(pause=pause)
    path = f'urls_{num}.txt'
    left = list(urls)
    for attempt in (1, 2):  # неудачные книги пробую ещё раз в конце
        for url in list(left):
            if stop_event.is_set():
                return
            if folder_size_gb(BOOK_DIR) > args.max_size:
                ptext(f'Папка {BOOK_DIR} больше {args.max_size} ГБ, останавливаю загрузку')
                stop_event.set()
                return
            if process_book(url):
                left.remove(url)
                with list_lock:
                    save_list(path, left)
    log.info(f'Поток {num} закончил, не скачано книг: {len(left)}')


def main():
    try:
        log.info('Программа стартовала')
        urls = collect_urls()
        if args.continue1:
            urls = read_saved_urls() + urls
        urls = list(dict.fromkeys(urls))  # без повторов: два потока не должны качать одну книгу
        ptext(f'Ссылок для загрузки: {len(urls)}')
        if not urls:
            return
        pause = to_float(args.pause) if args.pause else 0
        cores = max(1, min(args.cores, len(urls)))
        util.show_progress = cores == 1

        # делю ссылки по потокам и запоминаю их для --continue
        for old_file in glob.glob('urls_*.txt'):
            os.remove(old_file)
        threads = []
        for i in range(cores):
            part = urls[i::cores]
            save_list(f'urls_{i}.txt', part)
            threads.append(threading.Thread(target=worker, args=(i, part, pause), daemon=True))
        for thread in threads:
            thread.start()
        try:
            while any(t.is_alive() for t in threads):
                time.sleep(0.5)
        except KeyboardInterrupt:
            perror('Загрузка прервана пользователем, останавливаю потоки...')
            stop_event.set()
            for thread in threads:
                thread.join()

        left = read_saved_urls()
        if left:
            ptext(f'Не скачано книг: {len(left)}. Подробности в log.txt, продолжить: --continue 1')
        else:
            ptext('Все книги скачаны')
    except Exception as e:
        log.exception('\nПерехвачена ошибка в main')
        perror(e)
    finally:
        log.info('\nПрограмма завершена')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='booklead - Загрузчик книг из интернет-библиотек')
    parser.add_argument('--pdf', dest='pdf', default='', metavar='y', help='Создавать PDF-версии книг')
    parser.add_argument('--list', dest='list', default='', metavar='"list.txt"', help='Файл со списком книг')
    parser.add_argument('--url', dest='url', default='', metavar='"http://..."', help='Ссылка на книгу')
    parser.add_argument('--pause', dest='pause', default='0', metavar='1.0',
                        help='Пауза между HTTP-запросами в секундах')
    parser.add_argument('--cores', dest='cores', default=1, metavar='1', type=int,
                        help='Сколько книг качать параллельно')
    parser.add_argument('--continue', dest='continue1', default=0, metavar='0', type=int,
                        help='(0/1) Докачать то, что осталось в urls_*.txt')
    parser.add_argument('--max_size', dest='max_size', default=100, metavar='100', type=float,
                        help='Максимальный размер папки с загрузками в ГБ')
    args = parser.parse_args()
    if args.url or args.list or args.continue1:
        main()
    else:
        parser.print_help()
