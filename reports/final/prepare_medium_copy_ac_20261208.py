"""Create a Medium body from the annotated article without changing its evidence."""
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ARTICLE = HERE / 'reader_article_tutorial_ac_20261208.md'
BODY = HERE / 'reader_article_medium_body_ac_20261208.md'
MANIFEST = HERE / 'medium_body_manifest_ac_20261208.json'


def sha256(path):
    """Return the exact identity of one local source or image."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prose_words(text):
    """Count body whitespace tokens after removing code, equations, comments and images."""
    text = text.split('## References')[0]
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    text = re.sub(r'```.*?```', '', text, flags=re.S)
    text = re.sub(r'\$\$.*?\$\$', '', text, flags=re.S)
    text = re.sub(r'!\[[^\]]*\]\([^)]+\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    return len(text.split())


def main():
    """Remove audit markup and replace display equations with their verified PNG cards."""
    original = ARTICLE.read_text()
    body = re.sub(r'<!--.*?-->\n?', '', original, flags=re.S)
    title = 'Do Graphs Help Epigenetic Clocks?'
    body = body.replace('# ' + title + '\n', '', 1)
    cards = json.loads((HERE / 'medium_cards_ac_20261208/provenance.json').read_text())
    assert cards['article_sha256'] == sha256(ARTICLE)
    equations = re.findall(r'\$\$\n(.*?)\n\$\$', body, flags=re.S)
    assert len(equations) == len(cards['cards']) == 2
    for equation, card in zip(equations, cards['cards']):
        assert hashlib.sha256(equation.encode()).hexdigest() == card['raw_source_equation_sha256']
        path = ROOT / card['png']
        assert sha256(path) == card['png_sha256']
        alt = 'Residual GCN node update' if card['equation_number'] == 1 else 'CpG readout and inverse age transform'
        body = body.replace('$$\n' + equation + '\n$$', f'![{alt}]({path.relative_to(HERE)})', 1)
    # Medium body uses inline code labels for the five short mathematical symbols.
    symbols = {'b': 'b', 'i': 'i', r'\mu_F': 'μ_F', r'\sigma_F': 'σ_F', 'F': 'F'}
    body = re.sub(r'\$([^$\n]+)\$', lambda m: '`' + symbols[m[1]] + '`', body)
    body = re.sub(r'\n{3,}', '\n\n', body).strip() + '\n'
    assert body.startswith('By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.\n')
    assert '<!--' not in body and '$$' not in body
    assert not re.findall(r'(?<!!)\[[^\]]+\]\(((?!https?://)[^)]+)\)', body)
    assert re.findall(r'```python\n(.*?)\n```', body, re.S) == re.findall(r'```python\n(.*?)\n```', original, re.S)
    images = []
    for alt, target in re.findall(r'!\[([^\]]*)\]\(([^)]+)\)', body):
        path = (HERE / target).resolve()
        assert path.is_file() and path.is_relative_to(ROOT)
        images.append({'alt': alt, 'body_target': target, 'repository_path': str(path.relative_to(ROOT)), 'sha256': sha256(path), 'bytes': path.stat().st_size})
    assert len(images) == 12
    BODY.write_text(body)
    result = {'title_for_medium_title_field': title, 'body_path': str(BODY.relative_to(ROOT)), 'body_sha256': sha256(BODY), 'article_path': str(ARTICLE.relative_to(ROOT)), 'article_sha256': sha256(ARTICLE), 'article_prose_words': prose_words(original), 'prose_count_method': 'Before References; remove HTML comments, fenced code/output, display equations and image Markdown; replace ordinary links with labels; split on whitespace. Includes byline, headings, captions and inline math.', 'python_snippets_preserved': 5, 'images_to_upload': images, 'private_repository_hyperlinks': 0, 'html_audit_comments': 0, 'raw_display_equations': 0, 'published_to_medium': False}
    MANIFEST.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'images_to_upload'}))


if __name__ == '__main__':
    main()
