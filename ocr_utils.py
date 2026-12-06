import os

import requests


def ocr_space_file(filename, overlay=False, api_key=None, language='eng'):
    """ OCR.space API request with local file.
        Python3.5 - not tested on 2.7
    :param filename: Your file path & name.
    :param overlay: Is OCR.space overlay required in your response.
                    Defaults to False.
    :param api_key: OCR.space API key.
                    Defaults to the OCR_API_KEY environment variable.
    :param language: Language code to be used in OCR.
                    List of available language codes can be found on https://ocr.space/OCRAPI
                    Defaults to 'en'.
    :return: Result in JSON format.
    """

    api_key = api_key or os.environ.get('OCR_API_KEY')
    if not api_key:
        raise RuntimeError('OCR_API_KEY is missing from the environment.')

    payload = {
        'isOverlayRequired': overlay,
        'apikey': api_key,
        'language': language,
    }
    with open(filename, 'rb') as f:
        response = requests.post(
            'https://api.ocr.space/parse/image',
            files={'file': f},
            data=payload,
            timeout=(15, 90),
        )
    response.raise_for_status()
    return response.text


def ocr_space_url(url, overlay=False, api_key=None, language='eng'):
    """ OCR.space API request with remote file.
        Python3.5 - not tested on 2.7
    :param url: Image url.
    :param overlay: Is OCR.space overlay required in your response.
                    Defaults to False.
    :param api_key: OCR.space API key.
                    Defaults to the OCR_API_KEY environment variable.
    :param language: Language code to be used in OCR.
                    List of available language codes can be found on https://ocr.space/OCRAPI
                    Defaults to 'en'.
    :return: Result in JSON format.
    """

    api_key = api_key or os.environ.get('OCR_API_KEY')
    if not api_key:
        raise RuntimeError('OCR_API_KEY is missing from the environment.')

    payload = {
        'url': url,
        'isOverlayRequired': overlay,
        'apikey': api_key,
        'language': language,
    }
    response = requests.post(
        'https://api.ocr.space/parse/image',
        data=payload,
        timeout=(15, 90),
    )
    response.raise_for_status()
    return response.text


if __name__ == '__main__':
    test_file = ocr_space_file(filename='example_image.png', language='pol')
    test_url = ocr_space_url(url='http://i.imgur.com/31d5L5y.jpg')