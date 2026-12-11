"""Inventory of tracked files: lines, last commit date, and how many other tracked files name it.
Writes review/codereview/INVENTORY.tsv. Run from the repo root."""
import subprocess, os, re, collections
files = subprocess.run(['git','ls-files'],capture_output=True,text=True).stdout.split('\n')
files=[f for f in files if f]
# last commit date per file (one git log pass)
last={}
out=subprocess.run(['git','log','--format=@%cs','--name-only'],capture_output=True,text=True,encoding='utf-8').stdout
d=None
for line in out.split('\n'):
    if line.startswith('@'): d=line[1:]
    elif line and line not in last: last[line]=d
text_ext={'.py','.hpp','.cpp','.h','.cu','.cuh','.md','.txt','.yml','.yaml','.toml','.cmake','.sh','.pyi','.cfg','.json','.in'}
contents={}
for f in files:
    if os.path.splitext(f)[1] in text_ext or os.path.basename(f) in ('CMakeLists.txt',):
        try: contents[f]=open(f,encoding='utf-8',errors='replace').read()
        except Exception: pass
code_files=[f for f in contents if not f.startswith(('review/','documentation/'))]
doc_files=[f for f in contents if f.startswith(('review/','documentation/'))]
rows=[]
for f in files:
    base=os.path.basename(f); stem=os.path.splitext(base)[0]
    lines=contents[f].count('\n') if f in contents else -1
    size=os.path.getsize(f) if os.path.exists(f) else -1
    key = base if f.endswith(('.hpp','.h','.cuh','.md','.txt','.yml','.toml','.sh','.json')) else stem
    pat=re.compile(r'(?<![\w])'+re.escape(key)+r'(?![\w])')
    in_code=sum(1 for g in code_files if g!=f and pat.search(contents[g]))
    in_docs=sum(1 for g in doc_files if g!=f and pat.search(contents[g]))
    rows.append((f,lines,size,last.get(f,'?'),in_code,in_docs))
with open('review/codereview/INVENTORY.tsv','w',encoding='utf-8',newline='\n') as o:
    o.write('file\tlines\tbytes\tlast_commit\trefs_in_code\trefs_in_docs\n')
    for r in rows: o.write('\t'.join(map(str,r))+'\n')
print(len(rows),'files')
