"""Проверки контрактов геолокации, ОГРН и сборки рамок.

Проверки геолокации и ОГРН используют только источники regex и rules,
поэтому GLiNER не загружается. Проверки рамок подменяют predict.entity_boxes.
"""
from detectors import cascade
import predict


def test_geo_maps_to_geolocation_with_context():
    text = 'координаты: 55.755826, 37.617300'
    result = predict.predict_text(text, use=('regex', 'rules'))
    geo = [ent for ent in result if ent['type'] == 'ГЕОЛОКАЦИЯ']
    assert len(geo) == 1
    assert (geo[0]['start'], geo[0]['end']) == (12, 32)
    assert text[geo[0]['start']:geo[0]['end']] == '55.755826, 37.617300'
    assert not any(ent['type'] == 'ГОРОД' and ent['start'] < 32 and 12 < ent['end']
                   for ent in result)


def test_geo_maps_to_geolocation_without_context():
    text = '55.755826, 37.617300'
    result = predict.predict_text(text, use=('regex', 'rules'))
    geo = [ent for ent in result if ent['type'] == 'ГЕОЛОКАЦИЯ']
    assert len(geo) == 1
    assert (geo[0]['start'], geo[0]['end']) == (0, 20)
    assert text[geo[0]['start']:geo[0]['end']] == '55.755826, 37.617300'
    assert not any(ent['type'] == 'ГОРОД' for ent in result)


def test_ogrnip_not_mapped_to_ogrn():
    text = 'ОГРНИП 304770000133170'
    result = predict.predict_text(text, use=('regex', 'rules'))
    assert not any(ent['type'] == 'ОГРН' for ent in result)


def test_valid_ogrn_kept():
    text = 'ОГРН 1267780200313'
    result = predict.predict_text(text, use=('regex', 'rules'))
    ogrn = [ent for ent in result if ent['type'] == 'ОГРН']
    assert len(ogrn) == 1
    assert text[ogrn[0]['start']:ogrn[0]['end']] == '1267780200313'


def test_invalid_ogrn_control_digit_dropped():
    text = 'ОГРН 1267780200314'
    result = predict.predict_text(text, use=('regex', 'rules'))
    assert not any(ent['type'] == 'ОГРН' for ent in result)


def test_context_ok_rejects_15_digit_ogrn():
    assert not cascade._context_ok('304770000133170', 0, 15, 'ОГРН')
    assert cascade._context_ok('1267780200313', 0, 13, 'ОГРН')
    assert not cascade._context_ok('1267780200314', 0, 13, 'ОГРН')


def _image_entities_for_box(monkeypatch, box):
    page = {'text': 'abc', 'width': 100, 'height': 100}
    found = [{'start': 0, 'end': 3, 'type': 'URL', 'confidence': 0.9}]
    monkeypatch.setattr(predict, 'entity_boxes', lambda page, start, end, mode: [box])
    return predict._image_entities(page, found)


def test_box_two_pixels_wide_preserved(monkeypatch):
    assert _image_entities_for_box(monkeypatch, [0, 0, 2, 20]) == [
        {'bbox': [0, 0, 2, 20], 'type': 'URL', 'category': 'Иные', 'confidence': 0.9}]


def test_box_one_by_one_preserved(monkeypatch):
    assert _image_entities_for_box(monkeypatch, [0, 0, 1, 1]) == [
        {'bbox': [0, 0, 1, 1], 'type': 'URL', 'category': 'Иные', 'confidence': 0.9}]


def test_box_zero_width_after_rounding_dropped(monkeypatch):
    assert _image_entities_for_box(monkeypatch, [0, 0, 0.4, 20]) == []


def test_box_zero_height_after_rounding_dropped(monkeypatch):
    assert _image_entities_for_box(monkeypatch, [0, 0, 20, 0.4]) == []


def test_box_lines_keep_class_category_confidence(monkeypatch):
    page = {'text': 'abc', 'width': 100, 'height': 100}
    found = [{'start': 0, 'end': 3, 'type': 'URL', 'confidence': 0.9}]
    monkeypatch.setattr(
        predict, 'entity_boxes',
        lambda page, start, end, mode: [[0, 0, 2, 20], [0, 20, 2, 40]])
    out = predict._image_entities(page, found)
    assert len(out) == 2
    for ent in out:
        assert ent['type'] == 'URL'
        assert ent['category'] == 'Иные'
        assert ent['confidence'] == 0.9
