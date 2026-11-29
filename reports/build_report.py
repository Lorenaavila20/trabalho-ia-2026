"""Gera reports/relatorio.pdf a partir das tabelas/figuras em results/."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "results" / "tables", ROOT / "results" / "figures"
FONT, BOLD = "Helvetica", "Helvetica-Bold"
for reg, bold in [("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
    if Path(reg).exists():
        pdfmetrics.registerFont(TTFont("DV", reg)); pdfmetrics.registerFont(TTFont("DV-B", bold))
        FONT, BOLD = "DV", "DV-B"
        pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName=FONT, fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=4)
h1 = ParagraphStyle("h1", parent=body, fontName=BOLD, fontSize=12, leading=15, spaceBefore=8, spaceAfter=4, alignment=0)
h2 = ParagraphStyle("h2", parent=body, fontName=BOLD, fontSize=10, leading=13, spaceBefore=5, spaceAfter=3, alignment=0)
cap = ParagraphStyle("c", parent=body, fontSize=8, leading=10, alignment=1, textColor=colors.HexColor("#333333"))
cell = ParagraphStyle("cell", parent=body, fontSize=7.5, leading=9, alignment=0, spaceAfter=0)
title = ParagraphStyle("t", parent=body, fontName=BOLD, fontSize=15, leading=19, alignment=1, spaceAfter=2)
sub = ParagraphStyle("s", parent=body, alignment=1, fontSize=9.5)

P = lambda t, s=body: Paragraph(t, s)


def img(name, width_cm, caption):
    from PIL import Image as PI
    w, h = PI.open(F / name).size
    im = Image(str(F / name), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([im, P(caption, cap), Spacer(1, 4)])


def table(df, col_w=None, font=7.5):
    data = [[Paragraph(f"<b>{c}</b>", cell) for c in df.columns]] + \
           [[Paragraph(str(v), cell) for v in r] for r in df.values.tolist()]
    t = Table(data, colWidths=col_w, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


f3 = lambda x: f"{x:.3f}".replace(".", ",")
f2 = lambda x: f"{x:.2f}".replace(".", ",")

cv = pd.read_csv(T / "supervisionado_cv.csv"); te = pd.read_csv(T / "supervisionado_teste.csv")
pa = pd.read_csv(T / "supervisionado_parametros.csv"); info = json.load(open(T / "eda_info.json"))
res = pd.read_csv(T / "otimizacao_resumo.csv"); ref = pd.read_csv(T / "otimizacao_referencias.csv")
wil = pd.read_csv(T / "otimizacao_wilcoxon.csv"); env = json.load(open(T / "ambiente.json"))
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), env["processador"])

S = []
S += [P("Trabalho 2 – Aprendizado de Máquina e Computação Natural", title),
      P("G05IART0.02 – Inteligência Artificial · CEFET-MG, Campus Divinópolis · Prof. Tiago Alves de Oliveira · 2026/2", sub),
      P("<b>Grupo:</b> Lorena Ávila", sub), Spacer(1, 6)]

S += [P("1. Introdução", h1),
      P("Este relatório apresenta duas investigações. Na Parte 1, comparamos Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost na base "
        "<i>Pima Indians Diabetes</i>. Na Parte 2, resolvemos o <b>Problema 7 da lista oficial – “Problema de coloração de grafos minimizando o número de cores "
        "sem conflitos”</b> com Algoritmo Genético (AG), Otimização por Enxame de Partículas (PSO) e Sistema Imunológico Artificial (CLONALG), todos "
        "implementados pelo grupo (Python/NumPy). O código, as tabelas e as instruções de reprodução estão no repositório (tag <i>v1.0-submissao</i>). "
        "Ferramentas de IA generativa foram usadas como apoio ao desenvolvimento, conforme autorização do professor; os resultados foram gerados "
        "pelos scripts do repositório.")]

# ---------------- Parte 1
S += [P("2. Parte 1 – Aprendizado supervisionado", h1), P("2.1 Base de dados e justificativa", h2),
      P("<b>Base:</b> Pima Indians Diabetes Database (UCI Machine Learning Repository / Kaggle, <i>uciml/pima-indians-diabetes-database</i>); autoria: "
        "National Institute of Diabetes and Digestive and Kidney Diseases (Smith et al., 1988). A cópia foi obtida por um espelho público do arquivo "
        "(script <font face='Courier'>data/download.py</font>); a licença/condições de uso devem ser conferidas na página de origem. "
        "<b>Domínio:</b> mulheres com 21 anos ou mais, de ascendência Pima, com medidas clínicas (8 atributos numéricos: gestações, glicose, pressão diastólica, "
        "espessura de dobra cutânea, insulina, IMC, função de histórico familiar de diabetes e idade). <b>Alvo:</b> <i>Outcome</i> (1 = diagnóstico de diabetes em até cinco anos). "
        "<b>Tarefa:</b> classificação binária com 768 instâncias. Escolhemos a base por ser um problema real de saúde com desbalanceamento moderado e "
        "<i>dados faltantes disfarçados</i>, que exigem decisões de pré-processamento, e não por permitir acurácia alta (os modelos ficam em torno de 75%). "
        "Limitações da coleta: população única, amostra pequena e sem informação sobre o procedimento de medição.")]

S += [P("2.2 Análise exploratória", h2),
      P(f"A base tem {info['n_amostras']} amostras, {info['n_atributos']} atributos numéricos (todos contínuos ou inteiros), nenhuma duplicata e distribuição de alvo "
        f"de {info['alvo_contagem']['0']} negativos (65,1%) e {info['alvo_contagem']['1']} positivos (34,9%): desbalanceamento moderado, de modo que a acurácia sozinha "
        "pode superestimar o desempenho (um classificador que sempre responde “sem diabetes” já acerta 65,1%); por isso a seleção usa F1 macro. "
        "Não há células vazias, porém <b>valores 0 fisiologicamente impossíveis</b> aparecem em Glicose (5), Pressão (35), Dobra cutânea (227), Insulina (374) e IMC (11). "
        "Tratamos esses zeros como ausentes (regra de domínio, aplicada antes da divisão por não aprender nada dos dados): Insulina fica com 48,7% de ausentes e "
        "Dobra cutânea com 29,6%. Optamos por imputação pela mediana, ajustada somente nos folds de treino, em vez de remover registros (perderíamos metade da base). "
        "Não removemos <i>outliers</i> (valores altos de insulina e função de histórico são clinicamente plausíveis); seu efeito é mitigado pela padronização no KNN/SVM e é irrelevante para modelos baseados em árvores. "
        "Glicose e IMC são os atributos com maior separação entre as classes (Fig. 2) e correlação mais alta com o alvo.")]
S += [img("eda_alvo.png", 5.2, "Figura 1 – Distribuição da variável-alvo (contagem de pacientes por classe)."),
      img("eda_histogramas.png", 15.5, "Figura 2 – Histogramas dos atributos por classe (eixo y: frequência; zeros impossíveis tratados como ausentes).")]

S += [P("2.3 Pré-processamento, validação e protocolo", h2),
      P("Divisão estratificada 80/20 (614 treino / 154 teste, semente 42), feita <b>antes</b> de qualquer transformação aprendida. Imputação por mediana e padronização "
        "(quando o modelo é sensível à escala: KNN e SVM) ficam dentro de um <i>Pipeline</i> do scikit-learn, reajustado em cada fold de treino, evitando vazamento. "
        "Todos os modelos usam o mesmo particionamento e o mesmo <i>StratifiedKFold</i> de 5 folds (semente 42). Os hiperparâmetros foram escolhidos por "
        "<i>GridSearchCV</i> com F1 macro <b>apenas no treino</b>; o conjunto de teste foi usado uma única vez, para a avaliação final. "
        "Adicionamos uma ablação (KNN e SVM sem padronização), tratada apenas como análise: não participa da seleção de modelo."),
      P("<b>Modelos e grades:</b> Árvore (critério gini/entropia, profundidade {2,3,4,5,7,sem limite}, folha mínima {1,5,10,20}); KNN (k ∈ {3,5,7,11,15,21}, pesos uniformes/por distância); "
        "SVM (kernel linear/RBF, C ∈ {0,1; 1; 10; 100}); Random Forest (100/300/500 árvores, profundidade {3,5,8,sem limite}, folha mínima {1,3,5}); "
        "AdaBoost (50–400 estimadores, taxa de aprendizado {0,01; 0,1; 0,5; 1}, <i>stumps</i> como base).")]

main = cv[~cv.ablacao]
t1 = pd.DataFrame({"Modelo": cv.modelo,
                   "Acurácia": [f"{f3(a)} ± {f3(b)}" for a, b in zip(cv.accuracy_media, cv.accuracy_dp)],
                   "Prec. macro": [f"{f3(a)} ± {f3(b)}" for a, b in zip(cv.precision_macro_media, cv.precision_macro_dp)],
                   "Rev. macro": [f"{f3(a)} ± {f3(b)}" for a, b in zip(cv.recall_macro_media, cv.recall_macro_dp)],
                   "F1 macro": [f"{f3(a)} ± {f3(b)}" for a, b in zip(cv.f1_macro_media, cv.f1_macro_dp)],
                   "ROC-AUC": [f"{f3(a)} ± {f3(b)}" for a, b in zip(cv.roc_auc_media, cv.roc_auc_dp)]})
t2 = pd.DataFrame({"Modelo": te.modelo, "Acurácia": te.accuracy.map(f3), "Prec. macro": te.precision_macro.map(f3),
                   "Rev. macro": te.recall_macro.map(f3), "F1 macro": te.f1_macro.map(f3), "ROC-AUC": te.roc_auc.map(f3)})
t3 = pd.DataFrame({"Modelo": pa.modelo, "Melhores hiperparâmetros (busca no treino)": pa.melhores_parametros.str.replace('"', ''),
                   "F1 macro (busca)": pa.f1_macro_cv_busca.map(f3)})
S += [P("2.4 Resultados", h2),
      P("<b>Tabela 1 – Validação cruzada (5 folds, treino; média ± desvio-padrão).</b> Os hiperparâmetros foram escolhidos nos mesmos folds, então estes valores são ligeiramente otimistas.", body),
      table(t1, [3.2*cm, 2.8*cm, 2.8*cm, 2.8*cm, 2.8*cm, 2.8*cm]), Spacer(1, 5),
      P("<b>Tabela 2 – Conjunto de teste final (154 amostras, avaliado uma única vez).</b>", body),
      table(t2, [3.6*cm, 2.4*cm, 2.4*cm, 2.4*cm, 2.4*cm, 2.4*cm]), Spacer(1, 5),
      P("<b>Tabela 3 – Hiperparâmetros selecionados.</b>", body), table(t3, [3.3*cm, 10*cm, 2.7*cm]), Spacer(1, 6),
      img("supervisionado_f1.png", 11, "Figura 3 – F1 macro por modelo: validação cruzada (barras de erro = desvio-padrão) e teste final."),
      img("supervisionado_confusao.png", 17, "Figura 4 – Matrizes de confusão dos cinco modelos no teste (linhas: classe real; colunas: classe prevista)."),
      img("supervisionado_arvore.png", 17, "Figura 5 – Árvore de decisão selecionada (três primeiros níveis). Glicose e IMC dominam as divisões iniciais; regras completas em results/tables/arvore_regras.txt.")]

S += [P("2.5 Discussão", h2),
      P("<b>(a) Melhor modelo.</b> Na validação cruzada, o melhor F1 macro foi do SVM (0,750, kernel linear, C = 1), seguido de perto por Random Forest (0,747) e AdaBoost (0,737). "
        "No teste final, o melhor F1 macro foi do AdaBoost (0,727), e o SVM ficou em último (0,656). A inversão de ranking mostra que as diferenças entre modelos estão "
        "dentro do ruído: com 154 amostras de teste e desvios entre folds de 0,01–0,05, não há evidência para declarar um vencedor. "
        "Com exceção da árvore, todos os modelos ficam em ≈ 0,70–0,75 de F1 macro na validação cruzada; o recall macro (≈ 0,70–0,74) indica que a classe positiva é a mais difícil.<br/>"
        "<b>(b) Ensembles × árvore.</b> Na validação cruzada, Random Forest (+0,045 de F1 macro) e AdaBoost (+0,035) superaram a árvore individual (0,702). No teste, apenas o AdaBoost superou a árvore (0,727 contra 0,712); "
        "o Random Forest ficou abaixo (0,676). Portanto, a vantagem dos ensembles aparece na validação mais estável, mas não se confirmou de forma consistente no teste e não afirmamos superioridade geral. "
        "O Random Forest reduz variância ao agregar árvores treinadas em amostras <i>bootstrap</i> e com sorteio de atributos a cada divisão; o AdaBoost treina <i>stumps</i> sequencialmente, aumentando o peso dos exemplos classificados incorretamente.<br/>"
        "<b>(c) Pré-processamento em KNN e SVM.</b> A padronização melhorou o KNN (F1 macro de CV 0,731 contra 0,717 sem escala; teste 0,704 contra 0,639), pois distâncias sem escala são dominadas por Insulina e Glicose (faixas grandes). "
        "No SVM o efeito foi pequeno na validação (0,750 contra 0,747), porque o kernel linear escolhido com pequeno C converge e pondera atributos por coeficientes; "
        "sem padronização, porém, o otimizador exigiu muito mais iterações (avisos de não convergência com <i>max_iter</i> limitado). A imputação pela mediana é uma escolha simples; "
        "com metade de Insulina ausente, imputações mais elaboradas (p.ex. KNN-imputer) poderiam alterar os resultados e não foram testadas.<br/>"
        "<b>(d) Limitações.</b> Teste pequeno (um único <i>split</i>), sem repetição de partições; grades restritas; ausentes por zeros (dado informativo perdido); população específica, sem validade externa; "
        "e vazamento residual possível apenas no sentido otimista descrito na Tabela 1."), PageBreak()]

# ---------------- Parte 2
S += [P("3. Parte 2 – Problema 7: coloração de grafos", h1), P("3.1 Formulação", h2),
      P("<b>Problema:</b> dado um grafo não direcionado G = (V, E), atribuir uma cor a cada vértice de modo que vértices adjacentes tenham cores diferentes, minimizando o número de cores. "
        "<b>Variáveis de decisão:</b> c(v) ∈ {0, 1, …} para cada v ∈ V. <b>Restrição:</b> c(u) ≠ c(v) para toda aresta (u, v) ∈ E. "
        "<b>Função objetivo (minimização):</b> f(c) = |{c(v)}|, número de cores distintas. <b>Solução candidata comum:</b> uma <i>ordem de prioridade</i> dos vértices (permutação); "
        "o decodificador colore os vértices nessa ordem, atribuindo a cada um a menor cor ainda não usada por seus vizinhos (<i>first-fit</i>). "
        "Como todo vértice recebe uma cor diferente da de seus vizinhos já coloridos, <b>toda permutação decodifica em coloração válida</b> e toda coloração ótima é alcançável por alguma permutação "
        "(ordenando os vértices por classe de cor). A viabilidade é conferida por um avaliador independente (<font face='Courier'>is_valid_coloring</font>, aresta por aresta), "
        "e o objetivo reportado é sempre o f original da solução decodificada. <b>Critério de seleção comum</b> aos três métodos (para reduzir platôs): s(x) = f(x) + |última classe de cor|/(n+1), "
        "valor menor que 1 que só desempata soluções com mesmo f."),
      P("<b>Instâncias</b> (definidas antes da análise): três grafos aleatórios G(n, p) com sementes 1–3 — <i>rand50_p0.20</i> (50 vértices, 223 arestas), <i>rand100_p0.10</i> (100; 463) e <i>rand100_p0.30</i> (100; 1537) — "
        "e <i>queen8x8</i> (grafo da rainha 8×8, 64 vértices, 728 arestas, <b>número cromático conhecido = 9</b>). "
        "<b>Critério de parada:</b> orçamento de 20 000 avaliações da função objetivo por execução, contando inicialização, filhos, clones e partículas.")]

S += [P("3.2 Algoritmos (implementação própria)", h2),
      P("<b>AG.</b> População de 50 permutações; seleção por torneio (k = 3); cruzamento de ordem OX (pc = 0,9), que preserva a validade de permutação; mutação por inserção "
        "(remove um vértice e o reinsere em outra posição; pm = 0,3 por filho); elitismo de 2 indivíduos e substituição geracional. Parâmetros escolhidos por prática usual em problemas de permutação "
        "(população moderada para permitir ≈ 400 gerações no orçamento; mutação suave para não destruir ordens boas)."),
      P("<b>PSO (adaptação a permutações por chaves aleatórias).</b> Posição x ∈ [0,1]<super>n</super> (uma chave real por vértice), velocidade limitada a ±0,25, 30 partículas, inércia decrescente de 0,9 a 0,4 e c<sub>1</sub> = c<sub>2</sub> = 1,5. "
        "<b>Decodificação posição → decisão válida:</b> ordem = <i>argsort</i>(x) (chaves menores primeiro, empates resolvidos pelo índice) e depois coloração first-fit; "
        "o mapeamento é determinístico e <i>sempre</i> produz coloração válida, não se limitando a arredondar valores. "
        "Atualização individual (<i>pbest</i>) e coletiva (<i>gbest</i>) usam o critério s(x)."),
      P("<b>CLONALG.</b> 20 anticorpos (permutações); afinidade = −s(x), transformação monotônica do custo, com resultados reportados em f; clonagem proporcional ao ranking "
        "(β·N/rank clones, β = 0,5, ao menos 1); hipermutação inversamente proporcional à afinidade (1 + ⌊n · 0,1 · rank/(N−1)⌋ movimentos de inserção por clone, de modo que os melhores anticorpos mutam menos); "
        "seleção dos N melhores entre população e clones (μ + λ); e renovação dos d = 3 piores por novos anticorpos aleatórios (metadinâmica). "
        "Como qualquer permutação decodifica em coloração válida, a clonagem e a hipermutação preservam a viabilidade."),
      P("<b>Referências simples</b> (não substituem os métodos exigidos): DSATUR (construtivo clássico), guloso first-fit em ordem aleatória (100 amostras) e busca aleatória de permutações com o mesmo orçamento de 20 000 avaliações.")]

S += [P("3.3 Validação do avaliador e das restrições", h2),
      P("O arquivo <font face='Courier'>tests/test_optimization.py</font> verifica: (i) uma solução sabidamente viável (DSATUR no grafo de Petersen, χ = 3) e que o guloso na ordem por classes de cor "
        "não usa mais cores que ela; (ii) uma solução inválida (todos os vértices na mesma cor) é rejeitada pelo avaliador independente; (iii) o objetivo calculado coincide com o da coloração decodificada "
        "para permutações aleatórias; (iv) instância controlada (triângulo, χ = 3) resolvida pelo AG; (v) orçamento respeitado exatamente, viabilidade e reprodutibilidade com a mesma semente nos três algoritmos; "
        "(vi) na queen8x8 nenhuma solução válida usa menos que 9 cores. Os 5 testes passam (<font face='Courier'>pytest -q tests</font>).")]

S += [P("4. Experimentos e comparação", h1),
      P(f"<b>Protocolo:</b> {env['execucoes']} execuções independentes por método e instância, sementes {env['sementes'][0]}–{env['sementes'][-1]} (as mesmas para todos os métodos), "
        f"orçamento de {env['orcamento_avaliacoes']:,} avaliações por execução. Ambiente: Python {env['python']}, NumPy, CPU {cpu} ({env['plataforma']}), execução sequencial em um único processo. "
        "Como o tempo por avaliação é praticamente igual, o orçamento em avaliações é uma base de comparação justa; as pequenas diferenças de tempo vêm do custo das operações dos algoritmos (por exemplo, cópias de permutações).").replace(",", ".") if False else
      P(f"<b>Protocolo:</b> {env['execucoes']} execuções independentes por método e instância, sementes {env['sementes'][0]}–{env['sementes'][-1]} (as mesmas para todos os métodos), "
        f"orçamento de 20.000 avaliações por execução. Ambiente: Python {env['python']}, NumPy, CPU {cpu} ({env['plataforma']}), execução sequencial em um único processo. "
        "O tempo por avaliação é praticamente o mesmo, portanto o orçamento em avaliações é uma base de comparação razoável; as pequenas diferenças de tempo vêm do custo próprio dos operadores (por exemplo, cópias de permutações). "
        "A comparação não é perfeitamente equilibrada: os parâmetros de cada método foram fixados por prática usual, sem ajuste fino por instância.")]
r = res.copy()
rt = pd.DataFrame({"Instância": r.instancia, "Método": r.metodo, "Melhor": r.melhor.astype(int),
                   "Média ± dp": [f"{f2(a)} ± {f2(b)}" for a, b in zip(r.media, r.desvio)], "Mediana (IQR)": [f"{f2(a)} ({f2(b)})" for a, b in zip(r.mediana, r.IQR)],
                   "Viáveis (%)": r["viaveis_%"].map(lambda x: f"{x:.0f}"), "Tempo médio (s)": r.tempo_medio_s.map(f2), "Avaliações": r.avaliacoes.astype(int)})
S += [P("<b>Tabela 4 – Número de cores da melhor solução final em 20 execuções (menor é melhor); instância ordenada por média.</b>", body),
      table(rt, [2.7*cm, 3.0*cm, 1.4*cm, 2.6*cm, 2.4*cm, 1.7*cm, 2.0*cm, 1.7*cm])]
rf = pd.DataFrame({"Instância": ref.instancia, "|V|": ref.n_vertices, "|E|": ref.n_arestas, "Δ": ref.grau_max, "DSATUR": ref.DSATUR,
                   "Guloso aleat. (média de 100)": ref["guloso_aleatorio_media(100)"].map(f2), "Guloso aleat. (melhor)": ref["guloso_aleatorio_melhor(100)"].astype(int),
                   "χ conhecido": ref.cromatico_conhecido.fillna("").astype(str).str.replace(".0", "", regex=False)})
S += [Spacer(1, 6), P("<b>Tabela 5 – Referências simples.</b>", body), table(rf, [2.8*cm, 1.2*cm, 1.4*cm, 1.2*cm, 1.8*cm, 3.2*cm, 2.8*cm, 2.0*cm]), Spacer(1, 6),
      img("otimizacao_convergencia.png", 15.5, "Figura 6 – Curvas de convergência: melhor número de cores (mediana e quartis de 20 execuções) em função do número de avaliações da função objetivo (eixo x em escala logarítmica)."),
      img("otimizacao_boxplot.png", 17, "Figura 7 – Distribuição do número de cores finais por método e instância (20 execuções)."),]

S += [P("4.1 Análise", h2),
      P("<b>Qualidade.</b> Os três meta-heurísticos igualaram o DSATUR nas instâncias <i>rand50_p0.20</i> e <i>rand100_p0.10</i> (5 cores, bem abaixo da média do guloso aleatório, 6,7–6,9) e o superaram nas outras duas: no <i>rand100_p0.30</i> chegaram a 11 cores (DSATUR: 12; guloso aleatório: média de 14,4) e na <i>queen8x8</i> a 9 cores (valor ótimo conhecido) em poucas execuções (AG: 2 de 20; CLONALG: 1 de 20), enquanto o DSATUR usa 12. "
        "Na <i>rand50_p0.20</i> todos os métodos, inclusive a busca aleatória, atingiram 5 cores em todas as execuções (instância fácil, mantida apenas como controle). "
        "A busca aleatória de permutações foi competitiva (por exemplo, média 10,00 na queen8x8) mas ficou pior que AG/PSO/CLONALG nas instâncias maiores "
        "(rand100_p0.10: 5,70 contra 5,15–5,20; rand100_p0.30: 12,00 contra 11,75–11,80), indicando que os operadores exploram a estrutura do problema.<br/>"
        "<b>Comparação entre os três.</b> As médias de AG, PSO e CLONALG diferem muito pouco e, pelo teste de Wilcoxon pareado pelas sementes (Tabela 6), "
        "<b>nenhuma diferença é estatisticamente significativa</b> (todos p > 0,5 neste experimento). Não podemos afirmar que um dos três seja melhor; "
        "com 20 execuções e resultados discretos (poucos valores distintos), o teste tem baixo poder, e mudar parâmetros ou instâncias poderia alterar a conclusão. "
        "Apenas AG e CLONALG encontraram 9 cores na queen8x8; PSO e busca aleatória ficaram em 10 em todas as execuções.<br/>"
        "<b>Viabilidade.</b> 100% das melhores soluções passaram no avaliador independente em todas as execuções, pois o decodificador garante coloração válida; "
        "o custo dessa garantia é que a busca opera numa representação indireta (a mesma coloração pode vir de várias permutações), que introduz platôs.<br/>"
        "<b>Variabilidade e esforço.</b> Os desvios-padrão são baixos (0–0,47 cor); o tempo médio por execução (Tabela 4) cresce com o tamanho do grafo e é o menor na busca aleatória, que não tem operadores próprios. "
        "As curvas de convergência (Fig. 6) permitem comparar a velocidade de cada método por número de avaliações.")]
wt = pd.DataFrame({"Instância": wil.instancia, "Comparação": wil.comparacao, "p (Wilcoxon)": wil.p_wilcoxon.map(f3)})
S += [P("<b>Tabela 6 – Teste de Wilcoxon pareado (final de cada execução, sementes iguais).</b>", body), table(wt, [4*cm, 4*cm, 3*cm]), Spacer(1, 6)]

S += [P("5. Conclusão", h1),
      P("<b>Parte 1.</b> Em validação cruzada, SVM e Random Forest tiveram o melhor F1 macro; no teste, AdaBoost foi o melhor, mas as diferenças entre os quatro melhores modelos estão no ruído estatístico. "
        "A padronização foi importante para o KNN. Faltantes codificados como zero e desbalanceamento exigiram F1 macro e imputação dentro do pipeline. "
        "<b>Parte 2.</b> A representação por ordem de prioridade com decodificador guloso garantiu soluções sempre válidas e permitiu a comparação direta de AG, PSO e CLONALG com orçamento igual; "
        "os três igualaram ou superaram o DSATUR e superaram a busca aleatória nas instâncias maiores, sem diferença significativa entre si. "
        "A primeira representação que testamos (cor preferida por vértice + reparo) fez a busca aleatória empatar com os meta-heurísticos, o que levou à troca para a codificação por ordem; "
        "esse histórico ilustra o impacto da representação. <b>Limitações:</b> poucas instâncias, parâmetros não ajustados sistematicamente, e comparação não perfeitamente equilibrada. "
        "<b>Melhorias:</b> ajuste de parâmetros (p.ex., <i>irace</i>), instâncias DIMACS maiores, hibridização com busca local (<i>Tabucol</i>) e repetição de partições na Parte 1.")]
S += [P("Referências", h1),
      P("Smith, J. W. et al. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. <i>Proc. Symp. Computer Applications and Medical Care</i>. · "
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>JMLR</i> 12. · "
        "Brélaz, D. (1979). New methods to color the vertices of a graph. <i>CACM</i> 22(4) (DSATUR). · "
        "de Castro, L. N.; Von Zuben, F. J. (2002). Learning and optimization using the clonal selection principle. <i>IEEE Trans. Evol. Comput.</i> 6(3). · "
        "Kennedy, J.; Eberhart, R. (1995). Particle swarm optimization. <i>Proc. IEEE ICNN</i>. · "
        "Bean, J. C. (1994). Genetic algorithms and random keys for sequencing and optimization. <i>ORSA J. Computing</i> 6(2)."),
      P("<b>Reprodução:</b> ver README.md do repositório (instalação, comandos por parte, sementes e parâmetros).")]


def footer(c, d):
    c.saveState(); c.setFont(FONT, 7.5); c.setFillColor(colors.grey)
    c.drawCentredString(A4[0] / 2, 1.1 * cm, f"Trabalho 2 – IA · CEFET-MG · pág. {d.page}"); c.restoreState()


doc = SimpleDocTemplate(str(ROOT / "reports" / "relatorio.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Trabalho 2 – IA", author="Grupo")
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("ok")
