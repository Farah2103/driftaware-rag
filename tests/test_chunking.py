"""Offline tests: fake tokenizer only, no model download."""
import copy
import re

import pytest

from src.rag.chunking import ChunkingError, chunk_documents


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        assert kwargs['add_special_tokens'] is False
        assert kwargs['truncation'] is False
        assert kwargs['return_offsets_mapping'] is True
        offsets = [m.span() for m in re.finditer(r'\S+', text)]
        return {'input_ids': list(range(len(offsets))), 'offset_mapping': offsets}


@pytest.fixture
def doc():
    return dict(document_id='DOC-002', version=1, title='Fiber',
                category='SUBSCRIPTION', language='en',
                content='one two three four five six seven eight nine ten',
                corpus_version='v1')


def chunks(doc, size=4, overlap=1):
    return chunk_documents([doc], FakeTokenizer(), size, overlap)


def test_windows(doc):
    assert [c['text'] for c in chunks(doc)] == [
        'one two three four', 'four five six seven', 'seven eight nine ten']


def test_short(doc):
    assert len(chunks(doc, 256, 32)) == 1
    assert chunks(doc, 256, 32)[0]['text'] == doc['content']


def test_exact_size(doc):
    assert len(chunks(doc, 10, 3)) == 1


def test_tail(doc):
    assert chunks(doc, 4, 0)[-1]['text'] == 'nine ten'


def test_empty():
    assert chunk_documents([], FakeTokenizer(), 256, 32) == []


def test_metadata(doc):
    c = chunks(doc)[0]
    assert set(c) == {'chunk_id','document_id','version','title','category','language','text','corpus_version'}
    for k in ('document_id','version','title','category','language','corpus_version'):
        assert c[k] == doc[k]


def test_no_mutation(doc):
    before = copy.deepcopy(doc)
    chunks(doc)
    assert doc == before


def test_determinism_and_unique_ids(doc):
    assert chunks(doc) == chunks(doc)
    assert len({c['chunk_id'] for c in chunks(doc)}) == len(chunks(doc))


def test_same_document_new_snapshot(doc):
    other = dict(doc, corpus_version='v2')
    assert [c['chunk_id'] for c in chunks(doc)] == [c['chunk_id'] for c in chunks(other)]
    assert chunks(other)[0]['corpus_version'] == 'v2'


def test_changed_document(doc):
    assert chunks(dict(doc, version=2))[0]['chunk_id'] != chunks(doc)[0]['chunk_id']
    assert chunks(dict(doc, content='ONE two three four'))[0]['chunk_id'] != chunks(doc)[0]['chunk_id']


def test_original_characters(doc):
    doc['content'] = 'Café  299 MAD\nprix exact.'
    assert chunks(doc, 256, 32)[0]['text'] == doc['content']


@pytest.mark.parametrize('size,overlap', [(0,0),(-1,0),(4,-1),(4,4),(4,5),(True,0),(4,True),(4.5,1)])
def test_invalid_parameters(size,overlap):
    with pytest.raises(ChunkingError):
        chunk_documents([], FakeTokenizer(), size, overlap)


@pytest.mark.parametrize('field', ['corpus_version','content','document_id','title','category','language','version'])
def test_missing_field(doc,field):
    del doc[field]
    with pytest.raises(ChunkingError):
        chunks(doc)


def test_empty_content(doc):
    with pytest.raises(ChunkingError):
        chunks(dict(doc, content=' '))


def test_duplicate(doc):
    with pytest.raises(ChunkingError, match='Duplicate'):
        chunk_documents([doc,doc], FakeTokenizer(),4,1)


def test_bad_tokenizer(doc):
    with pytest.raises(ChunkingError, match='offset_mapping'):
        chunk_documents([doc], lambda *a,**k: {'input_ids':[0]},4,1)


def test_retokenization_growth(doc):
    class GrowingTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if text == 'one two three four':
                result['input_ids'].append(10)
                result['offset_mapping'].append((14,18))
            return result
    out = chunk_documents([doc], GrowingTokenizer(),4,1)
    assert out[0]['text'] == 'one two three'
    assert out[1]['text'].startswith('three ')
