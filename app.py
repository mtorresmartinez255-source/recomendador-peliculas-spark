"""CineSpark: exploración cinematográfica y recomendaciones MovieLens/Spark.
Servidor local, sin dependencias nuevas respecto a la versión Streamlit.
"""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, urlencode
from urllib.request import urlopen
from functools import lru_cache
from difflib import SequenceMatcher
import os, re, json, unicodedata, argparse
import pandas as pd

BASE = Path(__file__).resolve().parent
GENRES = ['Desconocido','Acción','Aventura','Animación','Infantil','Comedia','Crimen','Documental','Drama','Fantasía','Cine negro','Terror','Musical','Misterio','Romance','Ciencia ficción','Suspenso','Bélica','Western']
ORDER = ['Acción','Ciencia ficción','Comedia','Drama','Aventura','Terror','Romance','Animación','Suspenso','Crimen','Fantasía','Misterio','Infantil','Bélica','Musical','Documental','Western','Cine negro','Desconocido']
SECTIONS = ['Lo más popular','Mejor valoradas'] + ORDER

def normal(s):
    return ' '.join(re.findall(r'[a-z0-9]+', ''.join(c for c in unicodedata.normalize('NFKD',str(s).casefold()) if not unicodedata.combining(c))))

def split_title(s):
    m = re.search(r'\s*\((\d{4})\)\s*$',s)
    title = s[:m.start()].strip() if m else s
    if ', ' in title:
        a,b = title.rsplit(', ',1)
        if b in ('The','A','An'): title = b+' '+a
    return title, m[1] if m else ''

class Catalog:
    def __init__(self, movies, ratings, items, similarities):
        stats = ratings.groupby('movieID').rating.agg(votes='count',rating='mean')
        self.movies = {}
        flags = {int(r[0]): [g for g,x in zip(GENRES,r[5:24]) if x == '1'] for r in items}
        for r in movies.itertuples(index=False):
            mid=int(r.movieID); name,year=split_title(str(r.titulo))
            self.movies[mid] = dict(id=mid,title=name,year=year,original=str(r.titulo),genres=flags.get(mid,[]),votes=int(stats.loc[mid,'votes']) if mid in stats.index else 0,rating=round(float(stats.loc[mid,'rating']),2) if mid in stats.index else None)
        self.popular = sorted(self.movies.values(),key=lambda m:(-m['votes'],m['id']))
        self.best = sorted((m for m in self.popular if m['votes']>=50),key=lambda m:(-m['rating'],-m['votes'],m['id']))
        self.sim = similarities[['movieID_A','movieID_B','usuarios_comunes','similitud']].copy()
        self.sim['similitud']=self.sim.similitud.clip(0,1)
        self.stats = dict(movies=len(self.movies),ratings=len(ratings),users=int(ratings.userID.nunique()),pairs=len(self.sim))
    def group(self, name):
        if name == 'Lo más popular': return self.popular
        if name == 'Mejor valoradas': return self.best
        return [m for m in self.popular if name in m['genres']]
    def search(self,q,genre):
        pool=self.group(genre) if genre else self.popular
        q=normal(q); years=re.findall(r'\b(?:18|19|20)\d{2}\b',q)
        q=' '.join(t for t in q.split() if t not in years)
        if not q and not years: return pool
        hits=[]
        for m in pool:
            if years and m['year'] not in years: continue
            n=normal(m['title'])
            if not q: score=1
            elif q==n: score=5
            elif n.startswith(q): score=4
            elif q in n: score=3
            elif all(t in n for t in q.split()): score=2.5
            elif len(q)>=3:
                score=max(SequenceMatcher(None,q,n).ratio(),max((SequenceMatcher(None,q,w).ratio() for w in n.split()),default=0))
                if score<.68: continue
            else: continue
            hits.append((score,m))
        return [m for _,m in sorted(hits,key=lambda x:(-x[0],-x[1]['votes'],x[1]['id']))]
    def recommend(self,mid,minimum,limit):
        d=self.sim
        d=d.loc[((d.movieID_A==mid)|(d.movieID_B==mid))&(d.usuarios_comunes>=minimum)].copy()
        d['other']=d.movieID_B.where(d.movieID_A==mid,d.movieID_A)
        d=d.sort_values(['similitud','usuarios_comunes','other'],ascending=[False,False,True]).head(limit)
        return [dict(self.movies[int(r.other)],similarity=round(float(r.similitud)*100,2),common=int(r.usuarios_comunes)) for r in d.itertuples() if int(r.other) in self.movies]
    def ranking(self,minimum):
        d=self.sim[self.sim.usuarios_comunes>=minimum].sort_values(['similitud','usuarios_comunes','movieID_A','movieID_B'],ascending=[False,False,True,True]).head(10)
        return [dict(a=self.movies[int(r.movieID_A)]['original'],b=self.movies[int(r.movieID_B)]['original'],similarity=round(float(r.similitud)*100,4),common=int(r.usuarios_comunes)) for r in d.itertuples()]

def load_catalog():
    p=BASE/'resultados'/'modelo'; d=BASE/'DATOS'/'ml-100k'
    movies=pd.read_parquet(p/'peliculas'); sim=pd.read_parquet(p/'similitudes')
    ratings=pd.read_csv(d/'u.data',sep='\t',header=None,names=['userID','movieID','rating','timestamp'])
    items=[line.rstrip('\r\n').split('|') for line in (d/'u.item').read_text(encoding='latin-1').splitlines()]
    return Catalog(movies,ratings,items,sim)

@lru_cache(maxsize=2048)
def art_for(title, year, key):
    if not key: return {}
    params=dict(api_key=key,query=title,include_adult='false')
    if year: params['year']=year
    try:
        with urlopen('https://api.themoviedb.org/3/search/movie?'+urlencode(params),timeout=7) as res:
            items=json.load(res).get('results',[])
        def score(i): return max(SequenceMatcher(None,normal(title),normal(i.get(k) or '')).ratio() for k in ('title','original_title'))
        items=[i for i in items if (not year or str(i.get('release_date',''))[:4]==year) and score(i)>=.68]
        if not items: return {}
        m=max(items,key=score)
        def url(field,size):
            p=m.get(field)
            return 'https://image.tmdb.org/t/p/'+size+p if p and re.fullmatch(r'/[A-Za-z0-9_.-]+',p) else None
        return dict(poster=url('poster_path','w342'),backdrop=url('backdrop_path','w1280'))
    except Exception:
        return {}

HTML = r'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="google" content="notranslate"><title>CineSpark</title><style>
:root{color-scheme:dark;--bg:#090911;--muted:#b9b7cb;--accent:#b4a5ff}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% 0%,#25204b 0%,#10101a 30%,var(--bg) 65%);color:#fff;font:15px system-ui,sans-serif}button,input,select{font:inherit}button{cursor:pointer}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--accent);outline-offset:3px}header{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:30px;padding:17px 5%;background:#0b0b16e8;backdrop-filter:blur(18px);flex-wrap:wrap} .brand{font-weight:900;font-size:30px;letter-spacing:-2px;color:#fff;background:none;border:0;padding:0}.brand span{color:var(--accent)}nav{display:flex;gap:22px}nav button{border:0;background:none;color:var(--muted);padding:8px 0}nav button.active{color:white;border-bottom:2px solid var(--accent)}.search{margin-left:auto;display:flex;gap:8px;flex:0 1 330px}.search input{width:100%;min-width:0;background:#ffffff10;border:1px solid #ffffff30;border-radius:25px;padding:10px 15px;color:white}.search button{border:0;border-radius:25px;background:#ffffff15;color:white;padding:10px 15px}main{max-width:1700px;margin:auto;padding:24px 5% 40px}.hero{position:relative;min-height:clamp(330px,38vw,560px);display:flex;align-items:end;padding:clamp(25px,5vw,75px);border-radius:18px;overflow:hidden;background:radial-gradient(ellipse at 85% 20%,#6252a5,#1b1934 50%,#11111c);isolation:isolate}.hero:after{content:'';position:absolute;inset:0;background:linear-gradient(90deg,#090912ed 0%,#09091290 40%,transparent 85%),linear-gradient(0deg,#09091288,transparent 60%);z-index:-1}.hero img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;z-index:-2}.hero h1{font-size:clamp(34px,6vw,76px);letter-spacing:-.055em;line-height:1.02;margin:12px 0;max-width:800px}.eyebrow{font-size:12px;font-weight:750;letter-spacing:.18em;color:#d8ceff}.hero p{color:#e2deef;max-width:640px}.primary{background:white;color:#151321;border:0;border-radius:8px;padding:12px 22px;font-weight:750;margin-top:12px}.secondary{background:#ffffff10;color:white;border:1px solid #ffffff25;border-radius:8px;padding:10px 16px}.section{margin:32px 0}.section-head{display:flex;align-items:center;gap:10px;margin-bottom:12px}.section-head h2{margin:0;font-size:clamp(20px,2vw,29px);letter-spacing:-.025em}.section-head .more{margin-left:auto;background:none;border:0;color:#d6ccff;font-size:13px}.shelf{display:flex;overflow-x:auto;gap:14px;padding:5px 2px 13px;scroll-snap-type:x proximity;scrollbar-width:thin;scrollbar-color:#413858 transparent}.shelf .card{flex:0 0 clamp(132px,16vw,225px);scroll-snap-align:start}.card{display:block;text-align:left;color:white;background:none;border:0;padding:0;min-width:0}.poster{aspect-ratio:2/3;position:relative;border-radius:11px;overflow:hidden;background:linear-gradient(150deg,#463878,#181728 68%);border:1px solid #ffffff1c;transition:transform .18s,border-color .18s;display:flex;align-items:flex-end}.card:hover .poster{transform:translateY(-3px);border-color:#d1c4ff}.poster img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}.fallback{padding:12px;font-size:17px;font-weight:700;overflow-wrap:anywhere}.title{font-weight:650;margin-top:9px;line-height:1.3}.meta{font-size:12px;color:var(--muted);margin-top:5px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:23px 15px}.sentinel{height:28px;margin:15px 0}.filters{display:flex;gap:15px;flex-wrap:wrap;margin:24px 0}.filters label{display:grid;gap:5px;color:var(--muted)}select,input[type=number]{background:#191826;border:1px solid #ffffff28;color:white;padding:10px;border-radius:7px}.muted{color:var(--muted)}.notice{padding:20px;background:#ffffff09;border-radius:10px}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:14px}.metric{padding:20px;background:#ffffff09;border-radius:12px}.metric strong{font-size:28px;display:block;margin-top:8px}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #ffffff18}footer{padding:30px 5%;color:var(--muted);font-size:12px;border-top:1px solid #ffffff15}a{color:#d3caff}@media(max-width:650px){header{gap:12px;padding:12px 4%}nav{gap:12px;order:2;width:100%}.search{flex:1}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding:16px 4%}.hero{min-height:340px}.section-head h2{font-size:20px}}
</style></head><body><header><button class="brand" id="brand" aria-label="Inicio" translate="no">cine<span>spark</span></button><nav><button data-nav="home">Inicio</button><button data-nav="search">Explorar</button><button data-nav="rank">Ranking</button><button data-nav="project">Proyecto</button></nav><form class="search" id="searchform"><input id="query" aria-label="Buscar películas" placeholder="Buscar películas…" autocomplete="off"><button aria-label="Buscar">⌕</button></form></header><main id="main"></main><footer>CineSpark · UPQ · MovieLens 100k · Apache Spark<br><a href="https://www.themoviedb.org/" target="_blank" rel="noopener">Imágenes y datos de TMDB</a> · This product uses the TMDB API but is not endorsed or certified by TMDB.</footer><script>
const main=document.querySelector('#main'), input=document.querySelector('#query');let generation=0, bottomObserver=null;let artQueue=[],artActive=0,artCache=new Map();
const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n};
async function api(path,params={}){const r=await fetch('/api/'+path+'?'+new URLSearchParams(params));if(!r.ok)throw Error('No se pudo cargar la información.');return r.json()}
function artwork(id){if(!artCache.has(id)){artCache.set(id,new Promise(resolve=>{artQueue.push({id,resolve});pump()}))}return artCache.get(id)}
function pump(){while(artActive<4&&artQueue.length){const j=artQueue.shift();artActive++;api('art',{id:j.id}).then(j.resolve,()=>{artCache.delete(j.id);j.resolve({})}).finally(()=>{artActive--;pump()})}}
function setImage(node,url,alt){if(!url||!node.isConnected)return;const img=el('img');img.alt=alt;img.decoding='async';img.addEventListener('error',()=>img.remove());img.src=url;node.append(img)}
const posters=new IntersectionObserver(entries=>{for(const e of entries){if(e.isIntersecting){posters.unobserve(e.target);const node=e.target;artwork(node.dataset.id).then(a=>setImage(node,a.poster,node.dataset.title))}}},{rootMargin:'180px'});
function card(m){const b=el('button','card');b.type='button';b.addEventListener('click',()=>go('movie',{id:m.id}));const p=el('div','poster');p.dataset.id=m.id;p.dataset.title=m.title;p.append(el('span','fallback',m.title));b.append(p,el('div','title',m.title+(m.year?' ('+m.year+')':'')),el('div','meta',m.similarity!==undefined?`${m.similarity.toFixed(2)}% similar · ${m.common} usuarios`:`${m.rating===null?'':m.rating.toFixed(1)+' / 5 · '}${m.votes} votos`));posters.observe(p);return b}
function action(text,fn,cls='secondary'){const b=el('button',cls,text);b.onclick=fn;return b}
function hero(m,selected=false){const h=el('section','hero'), box=el('div');box.append(el('div','eyebrow',selected?'CINESPARK · PELÍCULA SELECCIONADA':'DESTACADA · LA MÁS POPULAR EN MOVIELENS'),el('h1','',m.title),el('p','',`${m.year||''} ${m.genres.join(' · ')}${m.votes?'  |  '+m.votes+' calificaciones':''}`));if(!selected)box.append(action('Ver películas similares',()=>go('movie',{id:m.id}),'primary'));h.append(box);artwork(m.id).then(a=>setImage(h,a.backdrop,m.title));return h}
function shelf(s){const section=el('section','section'),head=el('div','section-head');head.append(el('h2','',s.name));const more=action('Ver todo →',()=>go('search',{genre:s.name}),'more');head.append(more);const row=el('div','shelf');s.movies.forEach(m=>row.append(card(m)));const prev=action('‹',()=>row.scrollBy({left:-row.clientWidth*.8,behavior:'smooth'}));const next=action('›',()=>row.scrollBy({left:row.clientWidth*.8,behavior:'smooth'}));prev.setAttribute('aria-label','Desplazar a la izquierda');next.setAttribute('aria-label','Desplazar a la derecha');head.append(prev,next);section.append(head,row);return section}
function cleanup(){if(bottomObserver)bottomObserver.disconnect();main.querySelectorAll('.poster').forEach(p=>posters.unobserve(p));main.replaceChildren();window.scrollTo(0,0)}
function endless(load){const s=el('div','sentinel muted','Cargando más…');main.append(s);let busy=false,done=false;const v=generation;async function next(){if(busy||done||v!==generation)return;busy=true;bottomObserver.unobserve(s);try{done=!(await load(s));if(v!==generation)return;if(done)s.remove();else{busy=false;bottomObserver.observe(s)}}catch(e){if(v===generation){s.textContent='';s.append(action('Reintentar',()=>{busy=false;s.textContent='Cargando…';next()}))}}}bottomObserver=new IntersectionObserver(es=>{if(es.some(e=>e.isIntersecting))next()},{rootMargin:'400px'});bottomObserver.observe(s)}
async function home(v){const d=await api('home');if(v!==generation)return;main.append(hero(d.featured));d.sections.forEach(s=>main.append(shelf(s)));let offset=d.sections.length,allOffset=0,grid=null;endless(async marker=>{if(offset<d.totalSections){const page=await api('sections',{offset});if(v!==generation)return false;page.sections.forEach(s=>marker.before(shelf(s)));offset+=page.sections.length;return true}if(!grid){marker.before(el('h2','','Sigue explorando'));grid=el('div','grid');marker.before(grid)}const page=await api('search',{offset:allOffset});if(v!==generation)return false;page.movies.forEach(m=>grid.append(card(m)));allOffset+=page.movies.length;return allOffset<page.total})}
async function search(v,p){const q=p.q||'',genre=p.genre||'';input.value=q;main.append(el('h1','',q?'Resultados de búsqueda':genre||'Explora el catálogo'));if(q)main.append(el('p','muted','Búsqueda: '+q));const filter=el('div','filters'), select=el('select');select.append(new Option('Todos los géneros',''));const d=await api('home');if(v!==generation)return;d.groups.forEach(g=>select.append(new Option(g,g)));select.value=genre;select.onchange=()=>go('search',{q,genre:select.value});filter.append(select);main.append(filter);const count=el('p','muted'),grid=el('div','grid');main.append(count,grid);let offset=0;async function load(){const r=await api('search',{q,genre,offset});if(v!==generation)return false;count.textContent=`${r.total} películas encontradas`;r.movies.forEach(m=>grid.append(card(m)));offset+=r.movies.length;return offset<r.total}if(await load())endless(load)}
async function movie(v,p){const d=await api('movie',{id:p.id,minimum:p.minimum||50,limit:p.limit||20});if(v!==generation)return;main.append(hero(d.movie,true));const controls=el('div','filters'),l=el('label','','Usuarios en común (mínimo)'),n=el('input');n.type='number';n.min=1;n.max=943;n.value=p.minimum||50;l.append(n);const k=el('label','','Resultados'),sel=el('select');[10,20,30,50].forEach(x=>sel.append(new Option(x,x)));sel.value=p.limit||20;k.append(sel);const update=()=>go('movie',{id:p.id,minimum:Math.min(943,Math.max(1,Number(n.value)||50)),limit:sel.value},false);n.onchange=update;sel.onchange=update;controls.append(l,k);main.append(controls,el('h2','','Porque elegiste '+d.movie.title));if(!d.movies.length)main.append(el('p','notice','No hay coincidencias con ese mínimo. Prueba un valor menor.'));const grid=el('div','grid');d.movies.forEach(m=>grid.append(card(m)));main.append(grid,el('p','muted','La similitud del coseno compara patrones de calificación; no es una probabilidad de que te guste una película.'))}
async function rank(v,p){main.append(el('h1','','Las películas más conectadas'));const controls=el('div','filters'),l=el('label','','Usuarios en común (mínimo)'),n=el('input');n.type='number';n.min=1;n.max=943;n.value=p.minimum||50;l.append(n);n.onchange=()=>go('rank',{minimum:Math.min(943,Math.max(1,Number(n.value)||50))},false);controls.append(l);main.append(controls);const r=await api('rank',{minimum:n.value});if(v!==generation)return;const t=el('table'),h=el('tr');['Película A','Película B','Usuarios','Similitud'].forEach(x=>h.append(el('th','',x)));t.append(h);r.forEach(x=>{const tr=el('tr');[x.a,x.b,x.common,x.similarity+'%'].forEach(y=>tr.append(el('td','',y)));t.append(tr)});main.append(t,el('p','muted','Usa un mínimo de 1 para ver el ranking sin filtro adicional.'))}
async function project(v){const d=await api('home');if(v!==generation)return;main.append(el('h1','','Detrás de CineSpark'));const m=el('div','metrics');Object.entries({Películas:d.stats.movies,Calificaciones:d.stats.ratings,Usuarios:d.stats.users,'Pares distintos':d.stats.pairs}).forEach(([k,x])=>{const a=el('div','metric',k);a.append(el('strong','',x.toLocaleString('es-MX')));m.append(a)});main.append(m,el('h2','','Universidad Politécnica de Querétaro · Big Data'));['Miguel Torres Martínez · Carga y limpieza','Juan Daniel Velázquez Martínez · Self-Join y similitud del coseno','Asael Rodríguez León · Recomendaciones e interfaz','Python · PySpark · Parquet · Pandas · JavaScript'].forEach(x=>main.append(el('p','',x)));const a=el('a','','Repositorio en GitHub');a.href='https://github.com/mtorresmartinez255-source/recomendador-peliculas-spark';main.append(a)}
async function render(view,p){generation++;const v=generation;cleanup();document.querySelectorAll('[data-nav]').forEach(b=>b.classList.toggle('active',b.dataset.nav===view));try{await ({home,search,movie,rank,project}[view]||home)(v,p)}catch(e){if(v===generation)main.append(el('p','notice',e.message),action('Reintentar',()=>render(view,p)))}}
function go(view,p={},push=true){if(push)history.pushState({view,p},'', '#'+view+'?'+new URLSearchParams(p));else history.replaceState({view,p},'', '#'+view+'?'+new URLSearchParams(p));render(view,p)}
function fromHash(){const [view,params]=location.hash.slice(1).split('?');render(view||'home',Object.fromEntries(new URLSearchParams(params||'')))}
window.onpopstate=fromHash;document.querySelector('#brand').onclick=()=>{input.value='';go('home')};document.querySelectorAll('[data-nav]').forEach(b=>b.onclick=()=>{input.value='';go(b.dataset.nav)});document.querySelector('#searchform').onsubmit=e=>{e.preventDefault();go('search',{q:input.value.trim()})};fromHash();
</script></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        # Evita registrar búsquedas y consultas de la interfaz.
        pass
    def send_data(self,data,code=200,kind='application/json'):
        b=data.encode('utf-8') if isinstance(data,str) else json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
        self.send_response(code);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
    def do_GET(self):
        path=urlparse(self.path); q=parse_qs(path.query); c=self.server.catalog
        def get(name,default=''): return q.get(name,[default])[0]
        def num(name,default,lo,hi): return min(hi,max(lo,int(get(name,default))))
        def sections(offset,count):
            return [dict(name=n,movies=c.group(n)[:14]) for n in SECTIONS[offset:offset+count]]
        try:
            if path.path=='/': return self.send_data(HTML,kind='text/html')
            if path.path=='/api/home': return self.send_data(dict(featured=c.popular[0],sections=sections(0,3),totalSections=len(SECTIONS),groups=SECTIONS,stats=c.stats))
            if path.path=='/api/sections': return self.send_data(dict(sections=sections(num('offset',0,0,len(SECTIONS)),2)))
            if path.path=='/api/search':
                offset=num('offset',0,0,len(c.movies));g=get('genre');pool=c.search(get('q')[:150],g if g in SECTIONS else '')
                return self.send_data(dict(total=len(pool),movies=pool[offset:offset+24]))
            if path.path=='/api/movie':
                mid=num('id',50,1,100000)
                if mid not in c.movies: return self.send_data(dict(error='Película no encontrada'),404)
                return self.send_data(dict(movie=c.movies[mid],movies=c.recommend(mid,num('minimum',50,1,943),num('limit',20,1,50))))
            if path.path=='/api/rank': return self.send_data(c.ranking(num('minimum',50,1,943)))
            if path.path=='/api/art':
                m=c.movies.get(num('id',50,1,100000))
                return self.send_data(art_for(m['title'],m['year'],os.environ.get('TMDB_API_KEY','').strip()) if m else {})
            return self.send_data(dict(error='No encontrado'),404)
        except (ValueError,KeyError): return self.send_data(dict(error='Parámetros inválidos'),400)
        except (BrokenPipeError,ConnectionResetError): return
        except Exception: return self.send_data(dict(error='Error interno al cargar los datos'),500)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8501);args=parser.parse_args()
    try: catalog=load_catalog()
    except FileNotFoundError: raise SystemExit('Faltan los datos o el modelo. Ejecuta scripts/descargar_datos.sh y src/exportar_resultados.py desde el proyecto.')
    server=ThreadingHTTPServer((args.host,args.port),Handler);server.catalog=catalog
    print(f'CineSpark disponible en http://{args.host}:{args.port}',flush=True)
    print(f'Catálogo: {catalog.stats["movies"]} películas · TMDB: '+('configurada' if os.environ.get('TMDB_API_KEY','').strip() else 'sin clave'),flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
