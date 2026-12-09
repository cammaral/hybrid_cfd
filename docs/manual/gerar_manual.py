#!/usr/bin/env python3
"""Render the didactic manual from an immutable configuration snapshot.

Documentation only: no solver, training, checkpoint or source config is modified.
Usage: python gerar_manual.py SNAPSHOT.json --output MANUAL.pdf
Dependencies for this renderer: reportlab, matplotlib, numpy (separate from PINN).
"""
import argparse
import hashlib
import io
import json
import math
import textwrap
from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
    Spacer, PageBreak, KeepTogether, Table, LongTable, TableStyle, Preformatted, Image)
from reportlab.platypus.tableofcontents import TableOfContents

NAVY=colors.HexColor('#17334A');TEAL=colors.HexColor('#127C7D')
INK=colors.HexColor('#243746');MUTED=colors.HexColor('#5B6B78')
LIGHT=colors.HexColor('#F2F6F8');LINE=colors.HexColor('#DCE5E9');AMBER=colors.HexColor('#B96C14')
PAGE=(595.276,841.89);MARGIN=48;WIDTH=PAGE[0]-2*MARGIN
FONTDIR=Path('/System/Library/Fonts/Supplemental')
for name,file in [('Body','Arial.ttf'),('BodyBold','Arial Bold.ttf'),('BodyItalic','Arial Italic.ttf'),('Code','Andale Mono.ttf')]:
    path=FONTDIR/file
    if not path.exists():
        alternatives=list(Path('/usr/share/fonts').rglob('DejaVuSansMono.ttf' if name=='Code' else 'DejaVuSans-Bold.ttf' if name=='BodyBold' else 'DejaVuSans.ttf'))
        if not alternatives:raise FileNotFoundError(f'Font unavailable: {file}')
        path=alternatives[0]
    pdfmetrics.registerFont(TTFont(name,str(path)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='BodyItalic',boldItalic='BodyBold')
S={
 'body':ParagraphStyle('body',fontName='Body',fontSize=9.7,leading=14,textColor=INK,spaceAfter=8),
 'small':ParagraphStyle('small',fontName='Body',fontSize=8.2,leading=11.7,textColor=MUTED,spaceAfter=6),
 'h1':ParagraphStyle('h1',fontName='BodyBold',fontSize=23,leading=28,textColor=NAVY,spaceAfter=15,keepWithNext=True),
 'h2':ParagraphStyle('h2',fontName='BodyBold',fontSize=13.5,leading=18,textColor=TEAL,spaceBefore=12,spaceAfter=7,keepWithNext=True),
 'h3':ParagraphStyle('h3',fontName='BodyBold',fontSize=10.5,leading=14,textColor=NAVY,spaceBefore=9,spaceAfter=5,keepWithNext=True),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=8.1,leading=10.8,textColor=INK),
 'head':ParagraphStyle('head',fontName='BodyBold',fontSize=8.2,leading=10.8,textColor=colors.white),
 'code':ParagraphStyle('code',fontName='Code',fontSize=7.3,leading=9.4,textColor=INK,leftIndent=9,rightIndent=5,spaceBefore=6,spaceAfter=8,backColor=LIGHT,borderPadding=8),
}


def clean(text):
    for a,b in [('—','-'),('–','-'),('\u2011','-'),('−','-')]:text=text.replace(a,b)
    return text

def P(text,style='body'):
    return Paragraph(clean(text),S[style])

def literal(text):return escape(clean(str(text)))

def code(text):
    result=[]
    for line in clean(text).splitlines():
        line=line.replace('→','->').replace('≤','<=').replace('≥','>=')
        if len(line)<=102:result.append(line)
        else:
            result.extend(textwrap.wrap(line,102,subsequent_indent='  ',replace_whitespace=False,drop_whitespace=False))
    return Preformatted('\n'.join(result),S['code'])

def table(headers,rows,widths=None):
    widths=widths or [WIDTH/len(headers)]*len(headers)
    data=[[P(literal(v),'head') for v in headers]]
    for row in rows:data.append([P(literal(v),'cell') if not isinstance(v,Paragraph) else v for v in row])
    t=LongTable(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),('LINEBELOW',(0,0),(-1,0),.7,TEAL),('LINEBELOW',(0,-1),(-1,-1),.5,LINE)]))
    return t

def box(title,text):
    t=Table([[P(title,'h3')],[P(text,'body')]],colWidths=[WIDTH-22])
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),LIGHT),('BOX',(0,0),(-1,-1),.6,LINE),
                          ('LINEBEFORE',(0,0),(0,-1),3,TEAL),('LEFTPADDING',(0,0),(-1,-1),11),('RIGHTPADDING',(0,0),(-1,-1),11)]))
    return KeepTogether([t,Spacer(1,10)])

class Manual(BaseDocTemplate):
    def __init__(self,filename,stamp):
        super().__init__(str(filename),pagesize=PAGE,leftMargin=MARGIN,rightMargin=MARGIN,
                         topMargin=57,bottomMargin=48,title='hybrid_cfd | Manual de física, configurações e reprodução',author='Projeto hybrid_cfd')
        self.stamp=stamp
        self.addPageTemplates(PageTemplate(id='main',frames=[Frame(MARGIN,48,WIDTH,PAGE[1]-105,id='content',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=self.decor))
    def decor(self,canvas,doc):
        canvas.saveState()
        if doc.page>1:
            canvas.setStrokeColor(LINE);canvas.line(MARGIN,PAGE[1]-37,PAGE[0]-MARGIN,PAGE[1]-37)
            canvas.setFont('BodyBold',8);canvas.setFillColor(NAVY);canvas.drawString(MARGIN,PAGE[1]-27,'HYBRID_CFD  /  MANUAL E REGISTRO EXPERIMENTAL')
        canvas.setFont('Body',7.5);canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN,25,f'Snapshot {self.stamp}  |  Re = 10-50')
        canvas.drawRightString(PAGE[0]-MARGIN,25,f'{doc.page:02d}')
        canvas.restoreState()
    def afterFlowable(self,flowable):
        if self.page>1 and isinstance(flowable,Paragraph) and flowable.style.name in ('h1','h2') and flowable.getPlainText()!='Sumário navegável':
            level=0 if flowable.style.name=='h1' else 1
            text=flowable.getPlainText();key='sec-'+hashlib.sha1(text.encode()).hexdigest()[:12]
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text,key,level=level,closed=(level==0))
            self.notify('TOCEntry',(level,text,self.page,key))


def math_image(expression,path,width=WIDTH*.9):
    fig=plt.figure(figsize=(9,1.0));fig.patch.set_alpha(0)
    fig.text(.5,.5,'$'+expression+'$',ha='center',va='center',fontsize=16,color='#17334A')
    fig.savefig(path,dpi=200,bbox_inches='tight',pad_inches=.18,transparent=True);plt.close(fig)
    reader=ImageReader(str(path));w,h=reader.getSize();return Image(str(path),width=width,height=width*h/w)


def figures(snapshot,folder):
    g=next(f['data']['problem']['geometry'] for f in snapshot['files'] if f['path']=='configs/common.yaml')
    fig,ax=plt.subplots(figsize=(10,2.9));L,H,D=g['length'],g['height'],g['diameter'];cx,cy=g['center_x'],g['center_y']
    ax.add_patch(plt.Rectangle((0,0),L,H,facecolor='#EFF5F7',edgecolor='#17334A',lw=1.5))
    ax.add_patch(plt.Circle((cx,cy),D/2,color='#17334A'))
    for y in np.linspace(.045,H-.045,7):
        length=.12*(6*y*(H-y)/H**2)
        ax.annotate('',xy=(-.02,y),xytext=(-length-.02,y),arrowprops={'arrowstyle':'->','color':'#127C7D','lw':1.5})
    ax.annotate('D = 0,10 m',xy=(cx+.035,cy+.035),xytext=(.45,.32),arrowprops={'arrowstyle':'-','color':'#17334A'},fontsize=9)
    ax.text(1.18,H+.055,'Parede: u = v = 0',ha='center',fontsize=10,color='#17334A')
    ax.text(1.18,-.075,'Comprimento L = 2,20 m',ha='center',fontsize=10,color='#17334A')
    ax.text(-.19,-.005,'Entrada\nparabólica',ha='center',va='top',fontsize=9,color='#127C7D')
    ax.text(L+.045,H*.5,'Saída\np = 0\n∂u/∂x = ∂v/∂x = 0',va='center',fontsize=9,color='#17334A')
    ax.text(.45,.08,'Cilindro: u = v = 0',fontsize=9,color='#17334A')
    ax.set(xlim=(-.4,2.63),ylim=(-.13,.55),aspect='equal');ax.axis('off')
    path=folder/'geometry.png';fig.savefig(path,dpi=200,bbox_inches='tight');plt.close(fig)
    img=ImageReader(str(path));w,h=img.getSize();result={'geometry':(path,WIDTH,WIDTH*h/w)}
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    if snapshot['baseline_curves']:
        for c in snapshot['baseline_curves']:axes[0].plot(c['steps'],c['loss'],label=f"seed {c['seed']}",lw=1)
        axes[0].legend(fontsize=8)
    axes[0].set(xlabel='Passos Adam',ylabel='Loss de treinamento',yscale='log',title='A0_minmax - dados reais do piloto')
    t=np.arange(2501);lr0=1e-3;end=1e-5
    axes[1].plot(t,np.full_like(t,lr0,dtype=float),label='Constante')
    axes[1].plot(t,end+.5*(lr0-end)*(1+np.cos(np.pi*t/2500)),label='Cosseno')
    axes[1].plot(t,lr0*((end/lr0)**(1/3))**(t//833),label='Degraus')
    axes[1].plot(t,lr0*(end/lr0)**(t/2500),label='Exponencial')
    axes[1].set(xlabel='Passos Adam',ylabel='Learning rate',yscale='log',title='Perfis configurados - não são resultados')
    axes[1].legend(fontsize=8)
    for a in axes:a.grid(alpha=.2)
    fig.tight_layout();path=folder/'curves.png';fig.savefig(path,dpi=200);plt.close(fig)
    img=ImageReader(str(path));w,h=img.getSize();result['curves']=(path,WIDTH,WIDTH*h/w)
    return result

DESCRIPTIONS={
'A0_minmax':('Referência de condicionamento','Entradas em minmax; saídas e resíduos já têm escalas físicas normalizadas.'),
'A1_diameter':('Escala espacial D','Centraliza x,y no cilindro e divide por D, mantendo regra da cadeia e mesma PDE.'),
'A2_height':('Escala espacial H','Centraliza x,y no canal e divide por H; não altera unidades externas.'),
'B0_original':('Pesos originais','Momentum/continuidade = 1; cada termo de contorno = 0,5.'),
'B1_equal_bc':('Contornos reequilibrados','Eleva entrada, saída, paredes e cilindro a peso 1; mantém os demais fatores.'),
'B2_gradient_ema':('Balanço por gradientes','Atualiza/100 passos, EMA 0,9, fatores limitados a 0,1-10 sobre os pesos base.'),
'C0_fixed':('Colocação fixa','Mantém os mesmos pontos; resample_every = 0.'),
'C1_resample':('Reamostragem periódica','Reamostra a cada 200 passos; coincide com o default atual.'),
'C2_focused':('Cilindro e esteira','50% uniforme + 25% anel + 25% esteira, sem aumentar o número ativo.'),
'C3_residual_replace':('Substituição adaptativa','Metade uniforme e metade dos maiores resíduos em candidatos 4x; atualização/200.'),
'C4_continuous_re':('Re contínuo','Amostra colocação em [10,50]; a supervisão continua restrita aos Re de treino.'),
'M0_h64_d3_tanh':('Arquitetura de referência','64 neurônios por camada, 3 camadas ocultas, Tanh.'),
'M1_h32':('Largura 32','Muda somente a largura para 32.'),'M2_h128':('Largura 128','Muda somente a largura para 128.'),
'M3_d2':('Profundidade 2','Muda somente para duas camadas ocultas.'),'M4_d4':('Profundidade 4','Muda somente para quatro camadas ocultas.'),
'M5_silu':('Ativação SiLU','Troca somente a ativação; mesma inicialização linear de referência.'),
'M6_sine':('Ativação Sine','Seno comum; não é uma arquitetura SIREN com inicialização especial.'),
'M7_gelu':('Ativação GELU','Troca somente a ativação por GELU.'),'M8_softplus':('Ativação Softplus','Troca somente a ativação por Softplus.'),
'M9_sigmoid':('Ativação Sigmoid','Troca somente a ativação por Sigmoid.'),'M10_mish':('Ativação Mish','Troca somente a ativação por Mish.'),
'E0_adam_lr1e3':('Adam LR 1e-3','Controle do grupo de otimização, com scheduler cossenoidal.'),
'E1_lr1e4':('Adam LR 1e-4','Reduz somente o LR inicial; o mínimo continua 1e-5.'),
'E2_lr3e4':('Adam LR 3e-4','LR inicial intermediário; demais condições iguais.'),
'E3_adamw':('AdamW','AdamW com weight_decay = 1e-4; regularização é parte do fator estudado.'),
'E4_no_scheduler':('Adam sem scheduler','Mantém LR constante; repete o controle S0 de outro grupo.'),
'E5_lbfgs':('Refinamento L-BFGS','Após 2.500 passos Adam, 50 chamadas externas de L-BFGS; closures e custo separados.'),
'S0_constant':('LR constante','Mantém 1e-3 por todo o orçamento.'),'S1_cosine':('Cosseno','CosineAnnealingLR: 1e-3 até 1e-5.'),
'S2_step':('Degraus','StepLR em intervalos floor(T/3); gamma calculado para terminar em 1e-5.'),
'S3_exponential':('Exponencial','ExponentialLR com gamma = (LR_min/LR_inicial)^(1/T).'),
'D0_0':('Physics-only','Sem dados CFD na loss; seleção ainda pode ser assistida por CFD de validação.'),
'D1_64':('Supervisão esparsa','64 pontos por Re; 320 pontos no total dos cinco Re de treino.'),
'D2_256':('Supervisão 256','256 pontos por Re; 1.280 no total.'),'D3_1024':('Supervisão 1.024','1.024 pontos por Re; 5.120 no total.'),
'D4_4096':('Supervisão 4.096','4.096 pontos por Re; 20.480 no total. Requer referências aprovadas.')}
GROUP_NAMES={'normalization':'Normalização','loss':'Pesos da loss','sampling':'Amostragem','architecture':'Arquitetura e ativações','optimizer':'Otimização','scheduler':'Schedulers','data':'Quantidade de dados'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('snapshot',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    data=json.loads(a.snapshot.read_text());a.output.parent.mkdir(parents=True,exist_ok=True)
    assets=Path('tmp/pdfs/manual/assets');assets.mkdir(parents=True,exist_ok=True)
    stamp=datetime.fromisoformat(data['captured_end']);capture=stamp.strftime('%d/%m/%Y %H:%M:%S %Z')+' (São Paulo)'
    img=figures(data,assets);story=[]
    def add(text,style='body'):story.append(P(text,style))
    def chapter(title):
        story.append(PageBreak());add(title,'h1')
    def sub(title):add(title,'h2')
    def pic(name):
        path,w,h=img[name];story.append(Image(str(path),width=w,height=h));story.append(Spacer(1,6))
    def eq(expr,label):
        path=assets/(label+'.png');story.append(math_image(expr,path));story.append(Spacer(1,8))
    def b(title,text):story.append(box(title,text))
    files={f['path']:f for f in data['files']};plan=data['plan'];variants={r['variant']:r for r in plan if r['seed']==42}
    completed=[r for r in plan if r['state']=='concluido'];counts=Counter(r['seed'] for r in completed)
    # COVER
    story.extend([Spacer(1,52),P('CADERNO DO PROJETO','h2'),Spacer(1,13),
                  Paragraph('hybrid_cfd',ParagraphStyle('cover',fontName='BodyBold',fontSize=43,leading=48,textColor=NAVY)),
                  Spacer(1,14),P('Física, configurações<br/>e reprodução de experimentos','h1'),
                  P('Um guia didático para CFD com OpenFOAM e PINNs clássicas parametrizadas em Reynolds.','body'),Spacer(1,22)])
    story.append(table(['DOMÍNIO','CAMPANHA','INICIALIZAÇÕES'],[['Re = 10-50','37 variantes / 111 execuções','Seeds 42, 43 e 44']],[WIDTH/3]*3))
    story.append(Spacer(1,18));pic('geometry')
    b('Documento de referência e registro de estado',f'Capturado em <b>{capture}</b>. O PDF é uma fotografia datada, não um painel ao vivo. Na captura: <b>{len(completed)} execuções concluídas</b> e <b>{len(data["references"])} referências NPZ disponíveis</b>. Não há vencedor físico selecionado.')
    add('Versão 1.0 | Projeto de pesquisa | Texto em português','small')
    # READING / TOC
    chapter('Como usar este manual')
    add('Se você está começando, leia a física, siga o tutorial do capítulo 6 e consulte o catálogo antes de editar um YAML. Para rastrear um resultado, comece por sua pasta, abra config_used.json e só depois interprete métricas e figuras.')
    story.append(table(['Preciso de...','Onde encontrar'],[
        ['Entender o problema físico','Capítulos 1 e 2: geometria, Navier-Stokes, Reynolds e condições de contorno.'],
        ['Rodar do zero','Capítulo 6: ambiente, backends, CFD, treinos, retomada e notebook.'],
        ['Saber o que cada configuração muda','Capítulos 4 e 5, mais anexos A e B com o conteúdo dos 59 arquivos.'],
        ['Entender resultados e limitações','Capítulos 3 e 7: convergência, validação e estado real.'],
        ['Recuperar o histórico exato','Capítulo 8: snapshot JSON, hashes, versões Git e pastas imutáveis.']],[105,WIDTH-105]))
    b('Três distinções que evitam conclusões erradas','(1) Um processo terminar não prova acurácia. (2) A loss de treinamento não é o erro CFD. (3) Um resultado planejado não é uma execução concluída. Essas distinções são mantidas em todo o documento.')
    sub('Sumário navegável')
    toc=TableOfContents();toc.levelStyles=[ParagraphStyle('toc0',fontName='BodyBold',fontSize=9.1,leading=13.2,textColor=NAVY,spaceBefore=5),ParagraphStyle('toc1',fontName='Body',fontSize=8.3,leading=11.4,leftIndent=12,textColor=MUTED)]
    story.append(toc)
    chapter('1. O problema físico')
    sub('1.1 O que se quer prever')
    add('Queremos estimar a velocidade horizontal u, a velocidade vertical v e a pressão cinemática p de um fluido incompressível ao atravessar um canal com um cilindro. O cilindro cria gradientes, desvio do escoamento e uma esteira que torna a solução espacialmente heterogênea.')
    pic('geometry');add('Figura 1. Esquema geométrico e condições de contorno. As setas representam a entrada prescrita, não um campo de velocidade simulado.','small')
    g=files['configs/common.yaml']['data']['problem']['geometry']
    story.append(table(['Quantidade','Valor','Interpretação'],[
        ['L / H','2,20 m / 0,41 m','Comprimento e altura do canal'],['Centro do cilindro','(0,20; 0,20) m','Levemente fora da linha média y = 0,205 m'],['D','0,10 m','Diâmetro, usado na definição de Reynolds'],['U_mean','0,20 m/s','Velocidade média da entrada'],['U_max','0,30 m/s','Máximo do perfil parabólico'],['rho','1,0 kg/m³','Densidade de referência'],['b, apenas no CFD','0,01 m','Espessura de extrusão; uma camada em z, patches empty']],[100,100,WIDTH-200]))
    sub('1.2 O significado de Reynolds')
    eq(r'Re=\frac{U_{\mathrm{mean}}D}{\nu},\qquad \nu(Re)=\frac{U_{\mathrm{mean}}D}{Re}','reynolds')
    add('Re compara a importância da inércia com a difusão viscosa. Neste projeto, U_mean e D são mantidos fixos: variar Re equivale a variar a viscosidade cinemática nu. Re é adimensional; nu tem unidade m²/s.')
    story.append(table(['Re','nu (m²/s)'],[[str(r),f'{.02/r:.8f}'] for r in (10,20,30,40,50)],[WIDTH/2]*2))
    add('A definição precisa ser a mesma no OpenFOAM e na PINN. Usar velocidade máxima no lugar da média multiplica o Reynolds por 1,5 para este perfil e invalida uma comparação direta com tabelas de literatura.')
    sub('1.3 As equações que o modelo precisa satisfazer')
    add('A hipótese estacionária remove a derivada temporal. A hipótese incompressível impõe divergência nula. Sem forças de volume, as duas equações de momentum em variáveis primitivas são:')
    eq(r'\frac{\partial u}{\partial x}+\frac{\partial v}{\partial y}=0','continuity')
    eq(r'u\,u_x+v\,u_y+p_x-\nu(u_{xx}+u_{yy})=0','momentum_x')
    eq(r'u\,v_x+v\,v_y+p_y-\nu(v_{xx}+v_{yy})=0','momentum_y')
    add('Subscritos indicam derivadas espaciais. Convecção, gradiente de pressão e difusão viscosa precisam se equilibrar. A rede recebe Re como parâmetro, mas as equações não incluem derivadas em relação a Re.')
    b('Exemplo didático: resíduo zero pode ser uma solução inútil','u = v = 0 e p constante satisfazem as equações no interior. Porém, não satisfazem a entrada não nula. Por isso a PINN precisa de condições de contorno e avaliação independente, não apenas de resíduo pequeno.')
    sub('1.4 Pressão: unidade e gauge')
    add('O campo p de um solver incompressível OpenFOAM é pressão cinemática: p = P/rho, em m²/s². P, em Pa, é pressão mecânica. A escala dinâmica q = rho U²/2 é outra grandeza. Mesmo com rho = 1, a coincidência numérica não autoriza trocar unidades ou multiplicar pela densidade duas vezes.')
    add('As equações só usam gradientes de p: uma constante aditiva não muda a PDE. A saída p = 0 fixa essa referência. Ao avaliar o erro, o código alinha o gauge por uma única constante ponderada pelos volumes; não ajusta inclinação ou forma do campo.')
    sub('1.5 Condições de contorno')
    eq(r'u_{\mathrm{in}}(y)=6U_{\mathrm{mean}}\frac{y(H-y)}{H^2},\quad v_{\mathrm{in}}=0','inlet')
    story.append(table(['Fronteira','OpenFOAM','PINN'],[
        ['Entrada','codedFixedValue parabólico para U; p zeroGradient','Penaliza u - u_in(y) e v'],['Paredes / cilindro','noSlip; p zeroGradient','Penaliza u e v'],['Saída','U zeroGradient e p fixedValue = 0','Penaliza p, du/dx e dv/dx'],['Frente / fundo','empty: aproximação 2D','Não há coordenada z na rede']],[95,190,WIDTH-285]))
    add('A PINN não penaliza explicitamente as condições zeroGradient de pressão nas outras fronteiras aplicadas pelo OpenFOAM. Isso deve ser considerado na verificação de consistência junto aos contornos; as duas discretizações não são idênticas em todos os operadores de fronteira.')
    add('A saída adotada é compatível entre as duas implementações deste projeto, mas não é idêntica a toda condição do-nothing da literatura. O benchmark DFG Re=20 usa a mesma geometria básica e uma formulação de saída específica [1].')
    chapter('2. Como uma PINN aprende essa física')
    sub('2.1 A rede parametrizada')
    eq(r'(x,y,Re)\ \longmapsto\ f_\theta(x,y,Re)=(u,v,p)','network')
    add('A baseline é uma MLP com três camadas ocultas de 64 neurônios e ativação Tanh. Cada camada aplica uma transformação linear e uma não linearidade. Os parâmetros theta são ajustados pelo otimizador. Uma única rede atende ao intervalo [10,50], em vez de uma rede otimizada exclusivamente em Re=20.')
    add('As derivadas da PDE são obtidas por autograd em coordenadas físicas. O grafo precisa preservar as primeiras e segundas derivadas para que o backward da loss chegue aos pesos. Ativações e backends são testados além do forward.')
    sub('2.2 Normalização e regra da cadeia')
    eq(r'\hat x=2x/L-1,\quad\hat y=2y/H-1,\quad\widehat{Re}=2(Re-10)/40-1','normalization')
    eq(r'u=U\hat u,\quad v=U\hat v,\quad p=U^2\hat p','output_scales')
    add('A normalização padrão coloca as entradas em faixas controladas. As variantes por diâmetro e por altura mudam somente a transformação espacial de entrada. As saídas retornam a unidades físicas antes do cálculo das derivadas; o autograd aplica a regra da cadeia. Não se pode normalizar x e depois esquecer o fator de escala em du/dx.')
    add('Os resíduos de momentum são divididos por U²/D e a continuidade por U/D. Se as coordenadas fossem escritas em unidades de D e as velocidades em U, a difusão da PDE adimensional teria coeficiente 1/Re. A0 já tem essas escalas de saída e resíduo: não é uma loss crua em unidades SI.')
    sub('2.3 O que entra na loss')
    eq(r'\mathcal{L}=\sum_k\lambda_k\,\mathrm{mean}(r_k^2)','loss')
    story.append(table(['Família','Termos registrados','Peso base'],[
        ['PDE','pde_u, pde_v, continuity','1 por componente'],['Contorno','inlet, outlet, walls, cylinder','0,5 por componente'],['Dados opcionais','data_u, data_v, data_p','1 por componente']],[90,260,WIDTH-350]))
    add('Cada termo usa média, não soma. Portanto, aumentar a quantidade de dados não aumenta mecanicamente seu peso por um fator N. Ainda muda a cobertura, a variância do gradiente e o custo por passo. A PINN physics-only tem count_per_re = 0, mas sua escolha de checkpoint pode ser assistida por CFD de validação.')
    sub('2.4 Sementes, pontos e orçamento')
    add('A campanha usa seeds de treinamento 42,43,44. A seed de colocação é 1234 e a seed dos dados é 2026. Como esses controles são independentes, as três seeds de rede comparam inicializações usando pontos pareados. Eles não significam três geometrias diferentes ou três novas simulações CFD.')
    add('Um passo aqui é uma atualização do otimizador usando o lote ativo. O termo época não corresponde necessariamente a uma passagem por um conjunto fixo, pois a colocação pode mudar. O orçamento atual é 2.500 passos por configuração e seed, mais refinamento L-BFGS apenas na variante E5.')
    b('Treinabilidade e acurácia são perguntas diferentes','Uma configuração pode reduzir a loss rapidamente e ainda errar a esteira ou o campo de pressão. Outra pode custar mais por passo, mas atingir menor erro CFD. Por isso se registram tempo, avaliações, resíduos, contornos e métricas de campo separadamente.')
    chapter('3. CFD: de um caso preparado a uma referência confiável')
    sub('3.1 O encadeamento numérico')
    add('O Gmsh gera a malha; gmshToFoam converte a malha; checkMesh verifica qualidade e topologia; simpleFoam resolve a hipótese estacionária; postProcess escreve centros e volumes. pimpleFoam é usado em diagnósticos transientes. A conversão para NPZ acontece somente depois dos controles de aprovação.')
    story.append(table(['Estado','O que significa'],[
        ['not_created','A pasta ainda não foi preparada.'],['prepared','Dicionários e geometria existem, mas isso não comprova execução.'],['partially_executed','Há log/campos intermediários; avaliar retomada.'],['failed','Alguma etapa ou critério numérico falhou.'],['numerically_converged_unvalidated','SIMPLE atingiu a tolerância, mas a aprovação física ainda falta.'],['physically_approved','A revisão de malha/estabilidade e a rastreabilidade correspondem ao caso.']],[185,WIDTH-185]))
    add('campaign.json guarda identidade da configuração, hashes de entradas e malha e etapas concluídas. Não se reutiliza automaticamente uma pasta quando a configuração mudou. O runner preserva logs, usa lock por caso, tenta retomar campos completos e continua outros Re quando um deles falha.')
    sub('3.2 O que a malha precisa resolver')
    add('Há O-grid de quadriláteros junto ao cilindro, com escala 0,003 m, e região externa de escala 0,02 m. Uma caixa de esteira usa 0,008 m, até xc + 10D e |y-yc| até D. A extrusão 0,01 m tem uma camada em z. O mesmo protocolo de malha é usado nos diferentes Re.')
    add('A malha-base tem 13.878 células e passou no checkMesh. Foram comparadas escalas 1,25 / 1 / 0,8 em Re=10,30,50. Concordância das duas malhas mais finas é uma triagem de resolução; não é uma demonstração automática de GCI ou de regime assintótico.')
    story.append(table(['Re','Cd: base vs. fina','Pressão: base vs. fina','Estado do estudo'],[
        ['10','0,0389%','0,0950%','Triagem de resolução passou'],['30','0,0129%','0,0847%','Triagem de resolução passou'],['50','Não aceito','Não aceito','SIMPLE não convergiu nas três resoluções']],[45,120,130,WIDTH-295]))
    add('As grandezas de comparação incluem Cd, Cl absoluto, queda de pressão em sondas e u/U na esteira. O fluxo discreto de entrada difere do integral analítico em cerca de 0,1134% na malha-base; isso é registrado à parte do erro de conservação entrada/saída.')
    sub('3.3 Por que Re=50 exige cuidado')
    add('O confinamento é D/H = 0,244 e o cilindro é levemente excêntrico. O início das oscilações depende da geometria, perfil de entrada e definição de Reynolds. Trabalhos de estabilidade para cilindros confinados mostram dependência com o bloqueio [2]; um limiar de cilindro livre não deve ser transplantado sem verificar as definições.')
    add('SIMPLE é uma iteração para encontrar um estado estacionário. Oscilar entre suas iterações não é, por si só, uma série temporal física. Um transiente perturbado ajuda a investigar a estabilidade, mas deve distinguir resposta à perturbação de diferenças entre algoritmos numéricos. O controle sem perturbação foi incluído para essa finalidade.')
    b('Limitação física atual','Re=45,48,50 não atingiram a tolerância do SIMPLE no orçamento de 8.000 iterações. Esses campos não são exportados como referências estacionárias aprovadas. Um transiente quieto em horizonte finito também não prova estabilidade por autovalores. Não se mistura um snapshot transiente com uma referência estacionária para completar a tabela.')
    sub('3.4 Pressão, força e conservação')
    add('OpenFOAM integra fluxos volumétricos em m³/s na lâmina de espessura b. O diagnóstico 2D da PINN usa vazão por unidade de espessura, em m²/s. Para forças, Cd e Cl usam a escala rho U_mean² D b/2 no CFD e rho U_mean² D/2 por unidade de espessura na PINN. Não compare coeficientes calculados com U_max contra coeficientes baseados em U_mean.')
    sub('3.5 Exportação que não fabrica dados')
    add('O exportador exige U, p, C e V reais, arrays finitos, volumes positivos, Reynolds correto e centros no fluido. O NPZ contém x[N,3] = (x,y,Re), y[N,3] = (u,v,p), vol[N] e proveniência. Um SHA256 externo identifica os bytes exportados. require_approved permanece true; require_cfd=false em um piloto não libera dados não aprovados.')
    chapter('4. Desenho das ablações e critérios de seleção')
    sub('4.1 Treino, validação e teste')
    story.append(table(['Uso','Reynolds','Pode entrar na supervisão?'],[
        ['Treinamento','10, 20, 30, 40, 50','Sim, quando CFD estiver aprovado'],['Validação','15, 25, 35, 45','Não; somente seleção/avaliação'],['Teste reservado','12, 22, 32, 38, 48','Não; só após congelar a seleção']],[95,170,WIDTH-265]))
    add('Colocação contínua em [10,50] é permitida: pontos físicos sem rótulo não são dados CFD reservados. O loader supervisionado continua buscando exclusivamente os Re de treinamento. Este manual não abre campos de teste nem resultados de teste da PINN.')
    sub('4.2 Os sete grupos')
    group_order=['normalization','loss','sampling','architecture','optimizer','scheduler','data']
    story.append(table(['Ordem','Grupo','Variantes','Pergunta'],[
        ['1','Normalização','3','O condicionamento das entradas muda a aprendizagem?'],['2','Loss','3','O balanço de gradientes/contornos afeta a solução?'],['3','Amostragem','5','Onde e quando colocar o mesmo orçamento de pontos?'],['4','Arquitetura','11','Qual capacidade/ativação melhora campos e custo?'],['5','Otimização','6','Qual LR, otimizador ou refinamento ajuda?'],['6','Scheduler','4','Qual perfil de LR funciona com orçamento comparável?'],['7','Dados','5','Quanto a supervisão melhora a aprendizagem?']],[35,90,55,WIDTH-180]))
    add('São 37 variantes, não um produto cartesiano completo. Algumas referências são controles repetidos entre grupos: A0, B0, C1, M0, E0, S1 e D0 podem ter os mesmos fatores científicos. E4 e S0 também repetem o caso constante. Não conte esses controles como descobertas independentes; remova duplicatas ao escolher candidatas.')
    sub('4.3 Orçamentos e fases')
    story.append(table(['Fase','Orçamento','Critério de avanço'],[
        ['Infraestrutura','Smokes curtos e testes de backend','Código, derivadas e arquivos corretos'],['Piloto atual','2.500 passos x 3 seeds por variante','Compreender estabilidade/custo; sem alegar acurácia CFD'],['Confirmação autorizada','Até 3 candidatas x 10.000 passos x 3 seeds','Requer validação CFD aprovada; máximo 9 execuções'],['Teste final','Uma avaliação por modelo congelado','Manifesto de seleção e referências reservadas válidas']],[100,185,WIDTH-285]))
    add('O acompanhamento horário foi autorizado para verificar progresso e iniciar uma única fase de confirmação quando houver evidência suficiente. Isso não autoriza novas buscas ilimitadas. Na falta de CFD aprovado, a regra é registrar o bloqueio e pausar a seleção, preservando o teste.')
    sub('4.4 O que significa ser mais promissora')
    add('A métrica primária é a média, nos Re de validação, das MSE ponderadas por volume nas variáveis normalizadas u/U, v/U e p/U², após alinhar o gauge de pressão. As três seeds informam média e dispersão. Custo, resíduos, massa, contornos e erro na esteira são relatados separadamente. Training loss não escolhe o vencedor.')
    eq(r'S=\frac{1}{|\mathcal{R}_{val}|}\sum_{Re\in\mathcal{R}_{val}}\frac{1}{3}\sum_{j\in\{u,v,p\}}\frac{\sum_i V_i e_{ij}^2}{s_j^2\sum_i V_i}','selection')
    add('Aqui s = (U,U,U²). A ponderação igual é explícita no espaço adimensional. Erros L2 relativos continuam úteis, mas podem ser sensíveis a uma componente v muito pequena. A inferência de precisão física requer os campos de referência e os demais controles, não apenas esse número agregado.')
    sub('4.5 A literatura como hipótese, não receita')
    add('Wang, Teng e Perdikaris motivam investigar o desequilíbrio de gradientes [3]. Wu e colaboradores motivam comparar distribuição e renovação dos pontos [4]. O Expert’s Guide reforça condicionamento, protocolos e baselines reproduzíveis [5]. Isso justifica testar fatores separadamente, mas não prova que a técnica recomendada em outro problema será superior aqui.')
    chapter('5. Como ler e alterar configurações')
    sub('5.1 Dois runners, camadas de YAML')
    add('run_classical.py concentra treinos, grupos de ablação, análise, congelamento e teste final. run_cfd.py concentra preparação, simulação, auditoria, malha, estabilidade, exportação e verificação de referências. Novas combinações são YAMLs; não se cria um executável científico por variante.')
    story.append(table(['Camada','Papel'],[
        ['configs/common.yaml','Geometria, Re, escalas e valores comuns'],['configs/classical.yaml','Default da baseline: MLP, pontos, otimização e gates'],['configs/ablations/<grupo>/*.yaml','Delta de um fator em relação à base'],['configs/campaigns/*.yaml','Orquestração: ação, grupos, seeds, orçamento, saída e notebook'],['config_used.json de uma run','Configuração efetivamente resolvida; autoridade para interpretar aquele resultado']],[190,WIDTH-190]))
    add('Para treinos clássicos: common é mesclado com classical, depois com o delta da variante, e finalmente com as opções da campanha/CLI aplicáveis. O modo parametrizado fixa a interface de três entradas; o hash da configuração distingue orçamentos, seeds e fatores. Alterar um YAML atual não muda o significado do config_used.json já salvo.')
    sub('5.2 Default de partida')
    baseline=files['configs/classical.yaml']['data']
    story.append(table(['Chave','Valor','Por quê'],[
        ['model.hidden / base_blocks','64 / 3','Capacidade inicial moderada; ainda será comparada'],['model.activation','tanh','Ativação suave de referência'],['input_normalization','minmax','Condicionamento inicial controlado'],['sampling.interior','4096','Orçamento ativo por passo'],['BC: inlet/outlet/walls/cylinder','128 / 128 / 256 / 256','Mesmos orçamentos entre variantes'],['sampling.resample_every','200','Renova pontos sem aumentar o lote ativo'],['training.learning_rate','0.001','LR de referência'],['training.scheduler / min_learning_rate','cosine / 0.00001','Decaimento suave dentro do orçamento'],['training.steps','2500','Triagem solicitada, não critério de convergência'],['checkpoint_every / evaluate_every','500 / 500','Retomada e avaliação quando disponível'],['data.count_per_re / require_approved','0 / true','Physics-only por padrão; gate de dados preservado']],[185,110,WIDTH-295]))
    add('Na campanha, device é mps e seeds são [42,43,44]. No YAML-base, device=auto é portável e training.seed=42 é somente o default de uma execução individual. A lista da campanha é que gera as três execuções por variante.')
    sub('5.3 Exemplo real da campanha atual')
    story.append(code(files['configs/campaigns/pinn.yaml']['text']))
    b('Piloto sem CFD não equivale a liberação da supervisão','require_cfd=false permite rodar D0 sem campos de validação. data.require_approved=true continua ativo. D1-D4 não são convertidos em D0 quando faltam dados: são recusados e registrados como bloqueados.')
    sub('5.4 Mudanças seguras')
    add('Não edite YAMLs base durante uma campanha que ainda os lê. Crie uma variante nova ou uma campanha com saída própria. Antes de executar, use --dry-run. Não altere os JSONs efetivos de resultados concluídos. Um orçamento novo é outra identidade; não estenda silenciosamente o cosseno de uma execução antiga.')
    story.append(code('''# Exemplo: planejar apenas o grupo scheduler
python run_classical.py \\\n  --config configs/campaigns/pinn.yaml \\\n  --group scheduler --dry-run

# Executar o mesmo grupo, usando as seeds do YAML
python run_classical.py \\\n  --config configs/campaigns/pinn.yaml \\\n  --group scheduler'''))
    chapter('6. Tutorial: rodar do zero')
    sub('6.1 Obter a versão certa e preparar o ambiente')
    add('O caminho mais seguro nesta máquina é usar a pasta hybrid_cfd já existente e criar somente o ambiente virtual. Para uma máquina nova, obtenha uma cópia da mesma revisão do código. O endereço de origem é https://github.com/cammaral/hybrid_cfd.git.')
    b('A árvore local contém alterações não publicadas' if data['git_dirty'] else 'Identidade do código',f'Commit-base: <font name="Code">{data["git_head"]}</font>. Estado local com diferenças: <b>{"sim" if data["git_dirty"] else "não"}</b>. Um clone da origem pode não conter todos os YAMLs e recursos deste manual. Use o patch histórico e o mesmo commit-base, quando disponível; não presuma que o GitHub já recebeu as mudanças.')
    story.append(code('''# Somente se ainda não existir uma cópia do projeto:
git clone https://github.com/cammaral/hybrid_cfd.git
cd hybrid_cfd

# Se a pasta já existe, entre nela e pule o clone:
# cd ~/Research/hybrid_cfd

python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q'''))
    add('O ambiente observado usou Python 3.14.3 e PyTorch 2.15.0. Os requisitos têm limites mínimos, não um lock completo: uma instalação futura pode resolver versões diferentes. Registre python --version, a versão do Torch e o dispositivo antes de comparar resultados. Não altere uma instalação que está treinando apenas para copiar um número de versão.')
    sub('6.2 CPU, MPS e CUDA')
    story.append(code('''python run_backend_check.py --method MLP --device cpu

# Apple Silicon, com acesso ao Metal:
python run_backend_check.py --method MLP --device mps

# Somente em máquina com CUDA disponível:
python run_backend_check.py --method MLP --device cuda'''))
    add('O diagnóstico verifica forward, derivadas da PDE, backward, gradientes e atualização pelo otimizador. MPS exige float32: float64 não é suportado em Metal. auto prioriza CUDA, depois MPS, depois CPU; pedir um backend ausente gera erro. Não habilite fallback MPS para esconder operação incompatível. O sandbox do assistente pode ocultar Metal, por isso ausência dentro dele não prova ausência de GPU no Mac.')
    sub('6.3 Smoke antes do treino completo')
    story.append(code('''python run_classical.py --mode parametric \\\n  --device mps --smoke \\\n  --output results/classical_ablations/smoke_novo

# No CPU: substitua mps por cpu.
# Use sempre uma saída nova para um novo smoke.'''))
    add('O smoke é uma verificação curta de infraestrutura, não uma execução substituta dos 2.500 passos. Ele deve gerar config_used.json, history.csv, pesos iniciais/finais, checkpoint e métricas. Uma saída que já existe é protegida contra sobrescrita.')
    sub('6.4 Ativar OpenFOAM e preparar a campanha CFD')
    story.append(code('''command -v gmsh
command -v gmshToFoam checkMesh simpleFoam postProcess

# Mac: usar a instalação nativa já existente.
OF=/opt/homebrew/bin/openfoam
PY="$(pwd)/.venv/bin/python"
"$OF" "$PY" run_cfd.py \\\n  --config configs/campaigns/cfd.yaml --prepare-only

# Executar os 14 Reynolds:
"$OF" "$PY" run_cfd.py --config configs/campaigns/cfd.yaml'''))
    add('Em Linux/HPC, ative o ambiente OpenFOAM da instalação e use python sem o wrapper do Mac. Gmsh é uma ferramenta separada. Os arquivos do gerador visam a família OpenFOAM.com/ESI; valide a sintaxe de uma versão diferente antes de uma campanha inteira. Os comandos CFD podem demorar e retornar erro ao final se algum Re falhar, mesmo que outros tenham sido concluídos.')
    sub('6.5 Malha, estabilidade e auditoria')
    story.append(code('''"$OF" "$PY" run_cfd.py --config configs/campaigns/cfd_mesh.yaml
"$OF" "$PY" run_cfd.py --config configs/campaigns/cfd_stability.yaml
"$OF" "$PY" run_cfd.py --config configs/campaigns/cfd_stability_low.yaml
"$OF" "$PY" run_cfd.py --config configs/campaigns/cfd_stability_control.yaml
"$OF" "$PY" run_cfd.py --config configs/campaigns/cfd_audit.yaml'''))
    add('Os controles de baixo Re e sem perturbação não mudam a definição do problema: ajudam a interpretar o transiente. Diagnósticos parciais precisam ser inspecionados; o código atual recusa reiniciar silenciosamente uma pasta transiente parcial. Conserve os arquivos e use outra raiz apenas se a nova execução for justificada. O runner principal de casos possui retomada por estágios, mas isso não significa que toda rotina auxiliar retome qualquer interrupção.')
    add('Leia results/cfd_validation/cases.csv e os logs dos casos. Aprovação requer evidências compatíveis e hashes atuais. O YAML cfd_approve.yaml começa em Re=10 e 30; ele não aprova automaticamente todos os outros Re nem resolve o bloqueio de Re=50.')
    sub('6.6 Exportar e validar referências')
    story.append(code('''python run_cfd.py --config configs/campaigns/cfd_approve.yaml
python run_cfd.py --config configs/campaigns/cfd_export.yaml
python run_cfd.py --config configs/campaigns/cfd_references.yaml'''))
    add('Se a revisão ainda não passar, a recusa é o resultado correto. Não substitua o arquivo por dados sintéticos, não marque passed=true manualmente e não desligue require_approved para completar o experimento. Um NPZ válido conserva x, y, vol, Re, unidade de pressão, geometria e proveniência. Arquivos antigos sem esses controles não são aceitos automaticamente como equivalentes.')
    sub('6.7 Planejar e executar ablações')
    story.append(code('''# Planejamento completo, sem treinar:
python run_classical.py --config configs/campaigns/pinn.yaml --dry-run

# Campanha atual: 3 seeds e 2.500 passos por variante.
python run_classical.py --config configs/campaigns/pinn.yaml

# Para escolher um grupo, sem outro executável:
python run_classical.py --config configs/campaigns/pinn.yaml --group loss
python run_classical.py --config configs/campaigns/pinn.yaml --group architecture
python run_classical.py --config configs/campaigns/pinn.yaml --group scheduler
python run_classical.py --config configs/campaigns/pinn.yaml --group data'''))
    add('A campanha é sequencial: não é necessário abrir três processos MPS para obter três seeds. As execuções já concluídas e compatíveis são reaproveitadas quando resume=true. Antes de iniciar manualmente, confira se não existe outro processo da mesma campanha. O notebook não é um lançador de treinamento.')
    sub('6.8 Execução individual: physics-only e physics + data')
    story.append(code('''# Execução individual com validação exigida:
python run_classical.py --mode parametric --device mps \\\n  --steps 2500 --seed 42 --require-cfd \\\n  --output results/classical_ablations/manual_d0_s42

# Mesmo protocolo, com 64 pontos CFD por Re:
python run_classical.py --mode parametric --device mps \\\n  --steps 2500 --seed 42 --require-cfd \\\n  --extra configs/ablations/data/D1_64.yaml \\\n  --output results/classical_ablations/manual_d1_s42'''))
    add('Esses dois comandos exigem referências. Para uma exploração physics-only sem validação disponível, retire --require-cfd e mantenha count_per_re=0. No modo campanha, a escolha equivalente fica em campaign.require_cfd no YAML. A opção de dados positivos não funciona sem referências aprovadas de treino.')
    sub('6.9 Retomada sem perder a identidade')
    add('Para a campanha, repita o comando do YAML, que já tem resume=true. Para uma execução individual, repita exatamente as opções e a mesma saída, acrescentando --resume. O código verifica configuração e referências. Checkpoints incluem pesos, otimizador, scheduler, RNG e estados das estratégias. Não retome com um total de passos diferente.')
    add('Uma interrupção antes do primeiro checkpoint pode reiniciar dos pesos initial.pt; o histórico interrompido é preservado. Passos ainda não salvos podem precisar ser repetidos. L-BFGS é um refinamento opcional: sua retomada parte do checkpoint Adam, não de uma promessa de continuação da memória interna do L-BFGS.')
    sub('6.10 Notebook, tabelas e gráficos')
    story.append(code('''python -m pip install -r requirements-notebook.txt

# Abrir no VS Code ou outro cliente Jupyter:
# notebooks/acompanhar_campanha.ipynb
# Selecionar o kernel .venv/bin/python.

python run_classical.py --config configs/campaigns/pinn_analyze.yaml'''))
    add('O runner acrescenta um bloco de código, métricas e figura ao concluir uma execução. O notebook não precisa ficar rodando e não chama o modelo. Se um editor não recarregar mudanças externas, reabra o arquivo. A visão geral manual usa as fontes do projeto; cada bloco identifica variante e seed. Dados de teste reservado não são lidos.')
    sub('6.11 Confirmar candidatas e congelar antes do teste')
    add('Depois de obter referências e comparar três seeds, selecione até três configurações científicas distintas, não três controles duplicados. Crie um YAML de campanha separado para confirmação, mantendo os fatores da candidata e alterando somente orçamento/fase/saída. Exemplo didático para uma candidata A0; este exemplo não afirma que A0 já venceu:')
    story.append(code('''# Salvar como configs/campaigns/minha_confirmacao.yaml:
campaign:
  action: ablations
  group: normalization
  variants: [A0_minmax]  # substituir pela candidata revisada
  seeds: [42, 43, 44]
  steps: 10000
  stage: confirmation
  device: mps
  require_cfd: true
  resume: true
  output_root: results/classical_ablations/confirmation
  notebook: notebooks/acompanhar_campanha.ipynb

# Executar somente após criar o YAML e validar as referências:
python run_classical.py \\\n  --config configs/campaigns/minha_confirmacao.yaml'''))
    add('Após a decisão, preencha campaign.runs em pinn_selection.yaml com os caminhos finais escolhidos. Use os mesmos caminhos em pinn_final_test.yaml. As listas vazias do repositório são deliberadas: não existe vencedor selecionado. O primeiro comando congela hashes; o segundo verifica o manifesto e avalia o teste uma única vez.')
    story.append(code('''python run_classical.py --config configs/campaigns/pinn_selection.yaml
python run_classical.py --config configs/campaigns/pinn_final_test.yaml'''))
    add('Um marcador test_evaluation_started.json impede reutilizar inadvertidamente a avaliação. Se houver falha depois de abrir o teste, audite esse marcador e o estado antes de qualquer decisão. Não remova o marcador apenas para voltar a escolher hiperparâmetros usando o teste.')
    sub('6.12 Problemas frequentes')
    story.append(table(['Sintoma','Ação correta'],[
        ['MPS unavailable','Verificar acesso real ao Metal e versão do PyTorch; usar CPU explicitamente apenas se essa for a escolha do experimento.'],['float64 em MPS','Usar float32; double não deve ser enviado ao Metal.'],['Saída já existe','Retomar com configuração idêntica ou escolher uma saída nova. Não apagar resultados para contornar o aviso.'],['CFD ausente/não aprovado','Rever logs, qualidade e revisão. Manter o experimento supervisionado bloqueado.'],['SIMPLE chegou ao limite','Inspecionar convergência/forças; não confundir término com estabilidade. Uma extensão usa outra identidade.'],['Notebook sem novidades','Confirmar que o processo de treino está ativo; reabrir o arquivo ou executar a visão geral manual.'],['Falha de Gmsh/libiconv no Mac','Usar o runner que isola variáveis DYLD no subprocesso Gmsh; não trocar bibliotecas do sistema às cegas.']],[140,WIDTH-140]))
    chapter('7. Estado real e histórico de decisões')
    sub('7.1 Fotografia da campanha')
    add(f'Captura iniciada em {datetime.fromisoformat(data["captured_start"]):%d/%m/%Y %H:%M:%S} e encerrada em {stamp:%H:%M:%S}, fuso de São Paulo. A campanha continuou em segundo plano durante a documentação; números posteriores podem ser diferentes. Não se executou novo experimento para produzir este manual.')
    story.append(table(['Seed','Concluídas na captura'],[[str(seed),str(counts.get(seed,0))] for seed in (42,43,44)],[WIDTH/2]*2))
    summary=[]
    for group in group_order:
        rs=[r for r in plan if r['group']==group];c=Counter(r['state'] for r in rs)
        summary.append([GROUP_NAMES[group],str(len(rs)),str(c['concluido']),str(c['parcial']),str(c['aguarda CFD'])])
    story.append(table(['Grupo','Planejadas','Concluídas','Parciais','Aguardam CFD'],summary,[150,80,85,65,WIDTH-380]))
    pic('curves');add('Figura 2. À esquerda, históricos reais das seeds concluídas do controle A0. À direita, os perfis de LR configurados para o mesmo orçamento: são curvas de definição, não evidência de superioridade.','small')
    b('Sem escolha de vencedor',f'A captura encontrou <b>{len(data["references"])} arquivos NPZ</b> em data/cfd. Não há validação CFD completa que permita afirmar a melhor configuração. As losses e os diagnósticos independentes podem informar treinabilidade e consistência, mas não substituem o erro de referência.')
    sub('7.2 Estado dos 14 casos estacionários')
    rows=[]
    for case in data['cfd']:
        s=case['summary'];r=s['reynolds'];res=[v for v in s.get('last_outer_initial_residuals',{}).values() if v is not None]
        rows.append([f'{r:g}',str(s.get('last_time_or_iteration')),f'{max(res):.2e}' if res else 'ausente',f"{s.get('relative_mass_imbalance',float('nan')):.2e}",'SIMPLE convergiu' if s.get('steady_converged') else 'não convergiu','revisão presente' if case['physical_review_exists'] else 'sem aprovação'])
    story.append(table(['Re','Iteração','Resíduo máx.','Erro de massa','Numérico','Físico'],rows,[30,50,78,78,95,WIDTH-331]))
    add('Esta tabela mostra controles numéricos e de proveniência, não erros da PINN nos Reynolds reservados. Para detalhes atuais, consulte os relatórios consolidados e os arquivos de cada caso.')
    sub('7.3 Registro de decisões do trabalho')
    story.append(table(['Marco','Decisão','Efeito reprodutível'],[
        ['Backend','Separar MPS->CPU e conversão double em scrambling','O treino fica no dispositivo escolhido; diagnóstico independente na CPU.'],['Escopo clássico','Ampliar [10,40] para [10,50] e treinar em (x,y,Re)','Novo conjunto de Re; manter configurações efetivas antigas nos resultados.'],['Interfaces','Um runner CFD e um runner PINN, variações em YAML','Evita um executável científico por experimento.'],['Orçamento','Smokes curtos antes de pilotos de 2.500 passos','Smoke não é apresentado como experimento longo.'],['Ativações / scheduler','Sete ativações e grupo explícito de quatro schedulers','37 variantes catalogadas, sem busca cartesiana completa.'],['Seeds','Passar de uma inicialização para 42,43,44','111 execuções planejadas; reaproveitar a seed 42.'],['Notebook','Adicionar resultados por evento de conclusão','Não manter kernel ativo nem gastar tokens para redesenhar.'],['Continuação','Checagem horária e até três candidatas com 10.000 passos/seed','Só avançar com referência aprovada; preservar teste.']],[85,195,WIDTH-280]))
    add('Esses marcos são um registro operacional, não datas inferidas de commits. O histórico verificável em Git está abaixo; o snapshot exato preserva os arquivos desta captura.')
    sub('7.4 Versões das configurações encontradas no Git')
    if data['git_config_versions']:
        story.append(table(['Arquivo','Data do commit','Commit'],[[v['path'],v['commit_date'],v['commit'][:12]] for v in data['git_config_versions']],[220,180,WIDTH-400]))
    add('Data de commit é a data registrada pelo Git, não necessariamente o instante de cada decisão ou treinamento. O JSON histórico inclui o texto de cada versão encontrada e o conteúdo local completo. Arquivos ainda não commitados aparecem no snapshot local e no patch, não em um histórico Git inventado.')
    chapter('8. Rastreabilidade e atualização do histórico')
    sub('8.1 O que foi preservado')
    add(f'O snapshot <font name="Code">{a.snapshot.name}</font> contém os <b>{len(data["files"])} arquivos de configuração</b> com texto exato e SHA256, o plano das 111 execuções, as configurações efetivas resolvidas, os config_used.json encontrados, métricas concluídas, hashes de pesos finais, controles CFD e versões Git. Não carrega campos de teste da PINN.')
    add('Os anexos deste PDF são legíveis para consulta; o JSON é a fonte exata para cópia e auditoria. Algumas linhas longas podem ser quebradas visualmente no PDF. Para reproduzir uma run, a configuração efetiva salva nela tem precedência sobre um YAML que foi editado depois.')
    sub('8.2 Como as pastas se relacionam')
    story.append(code('''hybrid_cfd/
  configs/common.yaml, classical.yaml
  configs/ablations/<grupo>/<variante>.yaml
  configs/campaigns/<acao>.yaml
  cases/re<Re>_steady/             # entradas, malha, campos, logs
  cases/mesh_study/               # casos do estudo de malha
  cases/stability_consistent/     # transientes e controles
  data/cfd/re<Re>.npz             # somente referências aprovadas
  results/cfd_validation/         # auditorias e evidências
  results/classical_ablations/
    pilots2500/<grupo>/<variante>/s<seed>_<hash>/
    confirmation/                # somente quando autorizada/viável
    analysis/tables/
    analysis/figures/
  notebooks/acompanhar_campanha.ipynb
  docs/history/                  # snapshots e patch de reprodução
  output/pdf/                    # este manual'''))
    add('Uma pasta de treino reúne initial.pt, config_used.json, history.csv, checkpoint.pt, final.pt e metrics.json. best.pt e validation_history.jsonl só existem quando houve validação; não se criam arquivos de melhor checkpoint fictícios. Na variante E5, lbfgs_history.csv registra o refinamento e suas avaliações.')
    sub('8.3 Como manter um histórico que faça sentido')
    add('Antes de mudar um protocolo, salve um novo snapshot datado e anote o motivo. Não altere snapshots antigos. Use um novo YAML/identificador para uma hipótese nova. Se for mudar orçamento ou scheduler, não transforme uma run antiga em outra. Conserve config_used.json, hashes de referência, seed e ambiente junto dos resultados.')
    add('O renderer em docs/manual/gerar_manual.py apenas transforma um snapshot em PDF. Ele não inicia solvers nem treinos. Dependências de documentação ficam separadas do ambiente científico. Para reconstruir este manual, use o JSON de histórico como entrada e outro nome de PDF se quiser preservar versões anteriores.')
    story.append(code(f'''# Em um ambiente de documentação com reportlab e matplotlib:
python docs/manual/gerar_manual.py \\\n  docs/history/{a.snapshot.name} \\\n  --output output/pdf/manual_hybrid_cfd.pdf'''))
    sub('8.4 Código local e patch de reprodução')
    add('O repositório está associado ao commit-base informado no capítulo 6, mas há mudanças locais. O arquivo worktree_<snapshot>.patch registra diferenças de código/configuração relevantes, inclusive arquivos novos. Ele não contém casos CFD, pesos ou resultados de treinamento. O manifesto identifica o patch por SHA256.')
    add('Em uma cópia nova e limpa do mesmo commit-base, verifique o patch antes de aplicar. Se o commit-base não estiver acessível na origem, obtenha uma cópia dessa revisão; não force a aplicação sobre outro código. Os comandos abaixo são para outra cópia limpa, não para reaplicar as mudanças na pasta ativa:')
    patch_name=a.snapshot.name.replace('configs_','worktree_').replace('.json','.patch')
    story.append(code(f'''# Só em uma cópia limpa do commit-base correspondente:
git checkout {data['git_head']}
git apply --check docs/history/{patch_name}
git apply docs/history/{patch_name}'''))
    chapter('Anexo A. Catálogo das 37 variantes')
    add('Cada variante é um delta em relação à base descrita no capítulo 5. O conteúdo exato dos arquivos está no anexo B e no snapshot. Todas geram três configurações efetivas, uma por seed; a alteração de seed não altera o significado do delta.')
    for group in group_order:
        sub(GROUP_NAMES[group])
        rs=[r for r in plan if r['group']==group and r['seed']==42]
        rows=[]
        for r in rs:
            title,description=DESCRIPTIONS[r['variant']]
            allr=[v for v in plan if v['group']==group and v['variant']==r['variant']]
            done=sum(v['state']=='concluido' for v in allr)
            rows.append([r['variant'],description,f'{done}/3 concluídas'])
        story.append(table(['ID do YAML','O que muda','Estado na captura'],rows,[135,WIDTH-225,90]))
        if group=='scheduler':add('S2 usa intervalo 833 no orçamento de 2.500: reduções em 833, 1.666 e 2.499. Os decaimentos cosseno, degrau e exponencial compartilham LR inicial/final; o constante é o controle sem decaimento.','small')
        if group=='data':add('N refere-se a pontos por Reynolds de treinamento. Nenhum Re de validação ou teste entra na supervisão. Na captura, as variantes positivas aguardam referências; elas não contam como executadas.','small')
    chapter('Anexo B. Arquivos de configuração completos')
    add('Este inventário cobre todos os YAML/JSON encontrados em configs, inclusive legados. Os arquivos são classificados para evitar misturar esquemas. Os fragmentos aqui são exatamente os do snapshot, com quebras visuais em linhas longas. SHA256 completo e texto sem quebra artificial estão no JSON histórico.')
    base_paths=[p for p in files if p.count('/')==1]
    ordered=base_paths+sorted(p for p in files if '/campaigns/' in p)+[f'configs/ablations/{g}/{r["variant"]}.yaml' for g in group_order for r in plan if r['group']==g and r['seed']==42]
    legacy={'configs/pinn.yaml','configs/pinn_hybrid_h32_strong_q6_l3_frozen.yaml','configs/equation.yaml'}
    for path in ordered:
        item=files[path]
        if path in legacy:kind='LEGADO - esquema anterior; não usar como base da campanha atual'
        elif path=='configs/experiment.yaml':kind='HÍBRIDO - preservado; não é a configuração padrão clássica'
        elif path=='configs/smoke.yaml':kind='SMOKE AUXILIAR - não substitui o orçamento científico'
        elif '/campaigns/' in path:kind='ORQUESTRAÇÃO'
        elif '/ablations/' in path:kind='DELTA DE ABLAÇÃO'
        else:kind='BASE / FÍSICA / CFD'
        heading=P(literal(path),'h3')
        prefix=P(f'{kind}<br/>SHA256: <font name="Code">{item["sha256"]}</font>','small')
        firstlines='\n'.join(item['text'].splitlines()[:4])
        story.append(KeepTogether([heading,prefix,code(firstlines)]))
        remaining='\n'.join(item['text'].splitlines()[4:])
        if remaining:story.append(code(remaining))
    chapter('Referências e leituras orientadas')
    references=[
        ('[1] FEATFLOW. DFG benchmark 2D-1, Re=20. Geometria, perfil parabólico e definição das condições de contorno.', 'https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html'),
        ('[2] Sahin, M.; Owens, R. G. A numerical investigation of wall effects up to high blockage ratios on two-dimensional flow past a confined circular cylinder. Estabilidade dependente de confinamento; não fornece um limiar universal para este projeto.', 'https://research.itu.edu.tr/en/publications/a-numerical-investigation-of-wall-effects-up-to-high-blockage-rat/'),
        ('[3] Wang, S.; Teng, Y.; Perdikaris, P. Understanding and mitigating gradient pathologies in physics-informed neural networks. Motivação para investigar gradientes e pesos da loss.', 'https://arxiv.org/abs/2001.04536'),
        ('[4] Wu, C.; Zhu, M.; Tan, Q.; Kartha, Y.; Lu, L. A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks. Motivação para comparar amostragem e orçamento.', 'https://arxiv.org/abs/2207.10289'),
        ('[5] Wang, S.; Sankaran, S.; Wang, H.; Perdikaris, P. An Expert’s Guide to Training Physics-informed Neural Networks. Práticas e ablações reproduzíveis.', 'https://arxiv.org/abs/2308.08468'),
        ('[6] OpenFOAM Documentation. Case termination. Critérios de parada por resíduos de SIMPLE e controles PIMPLE.', 'https://doc.openfoam.com/2212/tools/processing/numerics/solvers/case-termination/'),
        ('[7] Raissi, M.; Yazdani, A.; Karniadakis, G. E. Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations. Exemplo de assimilação informada por Navier-Stokes; não é validação desta campanha.', 'https://doi.org/10.1126/science.aaw4741'),
        ('[8] Wu, Y.; Zhang, P.; Zhai, H. Scrambling ability of quantum neural network architectures. Motivação do projeto híbrido futuro, não hipótese alterada nesta campanha clássica.', 'https://doi.org/10.1103/PhysRevResearch.3.L032057')]
    for text,url in references:
        add(literal(text));add(f'<link href="{url}" color="#127C7D">{escape(url)}</link>','small')
    add('Fontes primárias consultadas para este manual em 09/12/2026. As equações e instruções operacionais foram confrontadas com os arquivos da árvore local. Nenhum ganho percentual de outro artigo foi transplantado para os resultados deste projeto.','small')
    add('Fim do manual. Para conhecer o estado posterior à captura, consulte o notebook e as métricas novas, preservando esta versão como histórico.','small')
    doc=Manual(a.output,stamp.strftime('%Y-%m-%d %H:%M'))
    doc.multiBuild(story)
    print(json.dumps({'pdf':str(a.output),'snapshot':str(a.snapshot),'pages':doc.page,'completed_at_capture':len(completed)},ensure_ascii=False))

if __name__=='__main__':main()
