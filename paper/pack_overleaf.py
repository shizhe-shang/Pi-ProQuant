"""Build a source-only archive with both Overleaf entry points at the root."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent


def package():
    files = [
        'main.tex', 'submission-details.tex', 'oup-authoring-template.cls',
        'manifest.txt', 'manuscript_figures/fig1_workflow.jpg',
        *(f'manuscript_figures/publication/Fig{i}.pdf' for i in range(2, 7)),
        'supplement/supplement.tex',
        *(f'supplement/figures/FigS{i}.pdf' for i in range(1, 6)),
    ]
    output = ROOT / 'submission' / 'Pi-ProQuant-Overleaf.zip'
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / output.name
        with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
            for name in files:
                z.write(ROOT / name, name.removeprefix('supplement/'))
            z.writestr('README-Overleaf.txt',
                       'Use XeLaTeX. Choose main.tex or supplement.tex as the main document.\n'
                       'Check submission-details.tex before submitting. References are inline.\n')
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError('ZIP integrity check failed')
        archive.replace(output)
    print(output)


if __name__ == '__main__':
    package()
