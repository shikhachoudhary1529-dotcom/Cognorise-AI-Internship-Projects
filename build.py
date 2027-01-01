import os, sys, nbformat as nb
from pathlib import Path
from nbclient import NotebookClient
for key in ['IPYTHONDIR','JUPYTER_RUNTIME_DIR','MPLCONFIGDIR','JUPYTER_CONFIG_DIR']:
    os.environ[key] = str(Path.cwd()/'.cache'/key)

os.environ['JUPYTER_PATH'] = str(Path(sys.prefix)/'share'/'jupyter')
os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
for folder in sys.argv[1:]:
    path = Path(folder)
    sections = (path/'model.py').read_text().split('# %% ')
    doc = nb.v4.new_notebook()
    doc.cells = [nb.v4.new_markdown_cell('# '+path.name.replace('_',' ').title()),nb.v4.new_code_cell(sections[0])]
    for section in sections[1:]:
        title, code = section.split('\n',1)
        doc.cells.extend([nb.v4.new_markdown_cell('## '+title), nb.v4.new_code_cell(code)])
    NotebookClient(doc,timeout=600,kernel_name='python3').execute(cwd=str(path.resolve()))
    for cell in doc.cells:
        for out in cell.get('outputs',[]):
            if out.output_type=='stream': print(out.text,flush=True)
    doc.cells[0] = nb.v4.new_markdown_cell((path/'findings.md').read_text())
    nb.write(doc,path/'analysis.ipynb')
