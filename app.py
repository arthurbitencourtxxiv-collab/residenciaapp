import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Planejador Inteligente de Residência",
    page_icon="📚",
    layout="wide"
)

# =========================================================
# ESTILO
# =========================================================
st.markdown("""
<style>
.block-container {
    padding-top: 1.3rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #1f2937;
    padding: 14px;
    border-radius: 16px;
}
h1, h2, h3 {
    letter-spacing: -0.4px;
}
.small-note {
    color: #9ca3af;
    font-size: 0.9rem;
}
.highlight-box {
    background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
    padding: 18px;
    border-radius: 18px;
    border: 1px solid #374151;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# ARQUIVOS
# =========================================================
ARQUIVO_DADOS = "dados.csv"
ARQUIVO_HISTORICO = "historico.csv"

# =========================================================
# 60 TEMAS MAIS COBRADOS
# =========================================================
TEMAS_60 = [
    "Síndrome coronariana aguda",
    "Insuficiência cardíaca",
    "Hipertensão arterial",
    "Emergências hipertensivas",
    "Arritmias (FA principalmente)",
    "Tromboembolismo pulmonar",
    "Asma",
    "DPOC",
    "Pneumonia",
    "Tuberculose",
    "Sepse / choque séptico",
    "Diabetes mellitus",
    "Cetoacidose diabética",
    "Estado hiperosmolar",
    "Distúrbios do sódio",
    "Distúrbios do potássio",
    "Distúrbios ácido-base / gasometria",
    "Insuficiência renal aguda",
    "Doença renal crônica",
    "Hepatites virais",
    "Cirrose e complicações",
    "Hemorragia digestiva alta",
    "Hemorragia digestiva baixa",
    "HIV e infecções oportunistas",
    "Abdome agudo",
    "Apendicite aguda",
    "Colecistite aguda",
    "Pancreatite aguda",
    "Trauma (ATLS geral)",
    "Trauma abdominal",
    "Trauma cranioencefálico",
    "Hérnias",
    "Obstrução intestinal",
    "Queimaduras",
    "Pré-natal de baixo risco",
    "Pré-eclâmpsia / eclâmpsia",
    "Síndromes hemorrágicas da gestação",
    "Trabalho de parto normal",
    "Partograma",
    "Diabetes gestacional",
    "Infecções na gestação (TORCH)",
    "Puerpério e complicações",
    "Planejamento familiar",
    "Câncer de colo do útero (rastreamento)",
    "Reanimação neonatal",
    "Icterícia neonatal",
    "Aleitamento materno",
    "Desidratação",
    "Diarreia aguda",
    "Infecções respiratórias na criança",
    "Asma na criança",
    "Crescimento e desenvolvimento",
    "Rastreamento",
    "Vacinação",
    "Testes diagnósticos",
    "Epidemiologia básica",
    "SUS: princípios e organização",
    "Atenção primária / ESF",
    "Indicadores de saúde",
    "Vigilância epidemiológica"
]

# =========================================================
# TEMAS DE MAIOR PESO PARA REVISÃO AUTOMÁTICA
# =========================================================
TEMAS_PESO_ALTO = {
    "Síndrome coronariana aguda",
    "Insuficiência cardíaca",
    "Hipertensão arterial",
    "Asma",
    "DPOC",
    "Pneumonia",
    "Sepse / choque séptico",
    "Diabetes mellitus",
    "Distúrbios do sódio",
    "Distúrbios do potássio",
    "Distúrbios ácido-base / gasometria",
    "Trauma (ATLS geral)",
    "Pré-natal de baixo risco",
    "Pré-eclâmpsia / eclâmpsia",
    "Desidratação",
    "Rastreamento",
    "Vacinação"
}

# =========================================================
# FUNÇÕES DE DADOS
# =========================================================
def carregar_dados():
    if os.path.exists(ARQUIVO_DADOS):
        df = pd.read_csv(ARQUIVO_DADOS)
    else:
        df = pd.DataFrame({
            "Tema": TEMAS_60,
            "Questões": [0] * len(TEMAS_60),
            "Acertos": [0] * len(TEMAS_60)
        })
    return normalizar_base_temas(df)


def carregar_historico():
    if os.path.exists(ARQUIVO_HISTORICO):
        return pd.read_csv(ARQUIVO_HISTORICO)
    return pd.DataFrame(columns=["Dia", "Acuracia"])


def salvar_dados(df):
    df.to_csv(ARQUIVO_DADOS, index=False)


def salvar_historico(hist):
    hist.to_csv(ARQUIVO_HISTORICO, index=False)


def inicializar_estado():
    if "dados" not in st.session_state:
        st.session_state.dados = carregar_dados()

    if "historico" not in st.session_state:
        st.session_state.historico = carregar_historico()


def normalizar_base_temas(df):
    """
    Garante que os 60 temas-base existam sempre no app.
    Preserva dados antigos quando o tema já existir.
    """
    df = df.copy()

    if "Tema" not in df.columns:
        df = pd.DataFrame(columns=["Tema", "Questões", "Acertos"])

    if "Questões" not in df.columns:
        df["Questões"] = 0
    if "Acertos" not in df.columns:
        df["Acertos"] = 0

    base = pd.DataFrame({
        "Tema": TEMAS_60,
        "Questões": [0] * len(TEMAS_60),
        "Acertos": [0] * len(TEMAS_60)
    })

    df = df[["Tema", "Questões", "Acertos"]].copy()

    merged = base.merge(
        df,
        on="Tema",
        how="left",
        suffixes=("_base", "")
    )

    merged["Questões"] = merged["Questões"].fillna(merged["Questões_base"])
    merged["Acertos"] = merged["Acertos"].fillna(merged["Acertos_base"])

    merged = merged[["Tema", "Questões", "Acertos"]]
    merged["Questões"] = pd.to_numeric(merged["Questões"], errors="coerce").fillna(0).astype(int)
    merged["Acertos"] = pd.to_numeric(merged["Acertos"], errors="coerce").fillna(0).astype(int)

    return merged


# =========================================================
# CÁLCULOS
# =========================================================
def preparar_df(df):
    df = normalizar_base_temas(df)
    df = df.copy()

    df["Questões"] = pd.to_numeric(df["Questões"], errors="coerce").fillna(0).astype(int)
    df["Acertos"] = pd.to_numeric(df["Acertos"], errors="coerce").fillna(0).astype(int)
    df["Acertos"] = np.minimum(df["Acertos"], df["Questões"])
    df["Erro"] = df["Questões"] - df["Acertos"]
    df["Acurácia"] = np.where(df["Questões"] > 0, df["Acertos"] / df["Questões"], 0.0)

    return df


def calcular_metricas(df):
    df = preparar_df(df)

    total_questoes = max(df["Questões"].sum(), 1)
    ac_global = df["Acertos"].sum() / total_questoes

    criticos = df.loc[df["Acurácia"] < 0.70, "Acurácia"].mean()
    if np.isnan(criticos):
        criticos = ac_global

    consistencia = 1 - df["Acurácia"].std()
    if np.isnan(consistencia):
        consistencia = 0

    consistencia = max(0, min(consistencia, 1))

    score = (0.55 * ac_global) + (0.30 * criticos) + (0.15 * consistencia)
    chance = max(0, min(score * 100, 100))

    return df, ac_global, criticos, consistencia, score, chance


def prever_tendencia(historico):
    if len(historico) < 5:
        return None

    hist = historico.copy()
    hist["Dia"] = pd.to_numeric(hist["Dia"], errors="coerce")
    hist["Acuracia"] = pd.to_numeric(hist["Acuracia"], errors="coerce")
    hist = hist.dropna().sort_values("Dia")

    if len(hist) < 5:
        return None

    X = np.array(hist["Dia"]).reshape(-1, 1)
    y = hist["Acuracia"].values

    modelo = LinearRegression()
    modelo.fit(X, y)

    futuro = np.array([[60]])
    previsao = modelo.predict(futuro)[0]

    return max(0, min(previsao, 1))


def classificar_tema(acuracia):
    if acuracia < 0.60:
        return "🔴 Reaprender"
    elif acuracia < 0.75:
        return "🟡 Revisar"
    return "🟢 Manter"


def calcular_prioridade(row):
    """
    Prioridade para revisão automática:
    - temas mais cobrados recebem bônus
    - baixa acurácia aumenta peso
    - mais erros aumenta peso
    - se nunca estudou, também sobe
    """
    peso_base = 1.35 if row["Tema"] in TEMAS_PESO_ALTO else 1.0
    peso_erro = row["Erro"] + 1
    peso_acuracia = 1 + (1 - row["Acurácia"])
    bonus_nao_estudado = 1.20 if row["Questões"] == 0 else 1.0

    return peso_base * peso_erro * peso_acuracia * bonus_nao_estudado


# =========================================================
# CRONOGRAMA 0-60 COM REVISÃO AUTOMÁTICA
# =========================================================
def gerar_cronograma_60_dias(df):
    """
    Estrutura:
    - Dias 0 a 59: 60 temas-base, ordenados por prioridade
    - Dia 60: revisão automática dos temas mais fracos / mais importantes
    """
    df = preparar_df(df).copy()
    df["Prioridade"] = df.apply(calcular_prioridade, axis=1)
    df = df.sort_values(by=["Prioridade", "Tema"], ascending=[False, True]).reset_index(drop=True)

    # 60 dias-base
    dias_base = list(range(0, 60))
    temas_ordenados = df["Tema"].tolist()[:60]

    plano = []
    for dia, tema in zip(dias_base, temas_ordenados):
        plano.append({
            "Dia": dia,
            "Tipo": "Tema novo",
            "Tema": tema,
            "Revisão automática": sugerir_revisao_do_tema(df, tema)
        })

    # dia 60 = revisão estratégica
    revisao_final = gerar_lista_revisao_final(df)

    plano.append({
        "Dia": 60,
        "Tipo": "Revisão geral",
        "Tema": "Revisão estratégica final",
        "Revisão automática": revisao_final
    })

    return pd.DataFrame(plano)


def sugerir_revisao_do_tema(df_priorizado, tema_atual):
    """
    Em cada dia, além do tema principal, sugere revisão curta automática
    de 1 a 2 temas críticos.
    """
    criticos = df_priorizado[
        (df_priorizado["Tema"] != tema_atual)
    ].copy()

    criticos = criticos.sort_values(by="Prioridade", ascending=False)

    top = criticos.head(2)["Tema"].tolist()

    if len(top) == 0:
        return "-"
    return " + ".join(top)


def gerar_lista_revisao_final(df):
    top_revisao = df.sort_values(by="Prioridade", ascending=False).head(8)["Tema"].tolist()
    return " | ".join(top_revisao)


# =========================================================
# GRÁFICOS
# =========================================================
def grafico_evolucao(hist):
    fig = px.line(
        hist,
        x="Dia",
        y="Acuracia",
        markers=True,
        title="Evolução da Acurácia"
    )
    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Dia",
        yaxis_title="Acurácia",
        yaxis_range=[0, 1],
        height=420
    )
    return fig


def grafico_pareto(df):
    pareto = preparar_df(df).copy()
    pareto = pareto.sort_values(by="Erro", ascending=False).reset_index(drop=True)
    pareto["Erro Acumulado"] = pareto["Erro"].cumsum()
    total_erros = max(pareto["Erro"].sum(), 1)
    pareto["Percentual Acumulado"] = pareto["Erro Acumulado"] / total_erros * 100

    fig = go.Figure()

    fig.add_bar(
        x=pareto["Tema"],
        y=pareto["Erro"],
        name="Erros"
    )

    fig.add_scatter(
        x=pareto["Tema"],
        y=pareto["Percentual Acumulado"],
        name="% acumulado",
        yaxis="y2",
        mode="lines+markers"
    )

    fig.update_layout(
        template="plotly_dark",
        title="Pareto dos Erros por Tema",
        xaxis=dict(title="Tema"),
        yaxis=dict(title="Erros"),
        yaxis2=dict(
            title="% acumulado",
            overlaying="y",
            side="right",
            range=[0, 100]
        ),
        height=500
    )

    return fig, pareto


def grafico_chance(chance):
    valor = max(0, min(chance, 100))
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=valor,
        number={"suffix": "%"},
        title={"text": "Chance Estimada de Aprovação"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"thickness": 0.3},
            "steps": [
                {"range": [0, 50], "color": "#3b0d0d"},
                {"range": [50, 75], "color": "#5a4300"},
                {"range": [75, 100], "color": "#0b3d2e"}
            ]
        }
    ))
    fig.update_layout(template="plotly_dark", height=340)
    return fig


# =========================================================
# APP
# =========================================================
def main():
    inicializar_estado()

    st.title("📚 Planejador Inteligente de Residência")
    st.markdown(
        '<div class="small-note">Cronograma integrado com 60 temas de alto rendimento + revisão automática, do dia 0 ao dia 60.</div>',
        unsafe_allow_html=True
    )

    abas = st.tabs([
        "📅 Cronograma",
        "📊 Lançamento",
        "📈 Evolução",
        "🧠 Pareto",
        "🎯 Aprovação",
        "📌 Decisão"
    ])

    # =====================================================
    # ABA 1 - CRONOGRAMA
    # =====================================================
    with abas[0]:
        st.subheader("Cronograma 0 → 60")

        cronograma = gerar_cronograma_60_dias(st.session_state.dados)

        c1, c2, c3 = st.columns(3)
        c1.metric("Dia inicial", "0")
        c2.metric("Dia final", "60")
        c3.metric("Temas-base", "60")

        st.dataframe(cronograma, use_container_width=True, height=650)

        csv = cronograma.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Baixar cronograma em CSV",
            data=csv,
            file_name="cronograma_residencia_0_a_60.csv",
            mime="text/csv"
        )

        st.markdown("### Como ler o cronograma")
        st.write("- **Tema novo** = assunto principal do dia")
        st.write("- **Revisão automática** = 1–2 temas críticos para revisão curta no mesmo dia")
        st.write("- **Dia 60** = revisão final estratégica dos temas mais prioritários")

    # =====================================================
    # ABA 2 - LANÇAMENTO
    # =====================================================
    with abas[1]:
        st.subheader("Lançamento de Questões e Acertos")

        df_editado = st.data_editor(
            preparar_df(st.session_state.dados)[["Tema", "Questões", "Acertos"]],
            use_container_width=True,
            num_rows="fixed",
            column_config={
                "Tema": st.column_config.TextColumn("Tema", disabled=True),
                "Questões": st.column_config.NumberColumn("Questões", min_value=0, step=1),
                "Acertos": st.column_config.NumberColumn("Acertos", min_value=0, step=1),
            }
        )

        df_editado["Acertos"] = np.minimum(df_editado["Acertos"], df_editado["Questões"])

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Salvar dados", use_container_width=True):
                st.session_state.dados = normalizar_base_temas(df_editado)
                salvar_dados(st.session_state.dados)
                st.success("Dados salvos com sucesso.")

        with col2:
            if st.button("Registrar evolução do dia", use_container_width=True):
                st.session_state.dados = normalizar_base_temas(df_editado)
                salvar_dados(st.session_state.dados)

                _, ac_global, _, _, _, _ = calcular_metricas(st.session_state.dados)

                if len(st.session_state.historico) == 0:
                    proximo_dia = 0
                else:
                    ultimo = int(pd.to_numeric(st.session_state.historico["Dia"], errors="coerce").max())
                    proximo_dia = min(ultimo + 1, 60)

                novo = pd.DataFrame([{
                    "Dia": proximo_dia,
                    "Acuracia": ac_global
                }])

                hist = pd.concat([st.session_state.historico, novo], ignore_index=True)
                hist = hist.drop_duplicates(subset=["Dia"], keep="last").sort_values("Dia").reset_index(drop=True)

                st.session_state.historico = hist
                salvar_historico(hist)

                st.success(f"Evolução registrada no dia {proximo_dia}.")

        st.markdown("### Classificação atual")
        prev = preparar_df(df_editado)
        prev["Ação"] = prev["Acurácia"].apply(classificar_tema)
        prev["Prioridade"] = prev.apply(calcular_prioridade, axis=1)

        st.dataframe(
            prev[["Tema", "Questões", "Acertos", "Acurácia", "Ação", "Prioridade"]],
            use_container_width=True
        )

    # =====================================================
    # ABA 3 - EVOLUÇÃO
    # =====================================================
    with abas[2]:
        st.subheader("Evolução ao Longo dos Dias")

        hist = st.session_state.historico.copy()

        if len(hist) > 0:
            hist["Dia"] = pd.to_numeric(hist["Dia"], errors="coerce")
            hist["Acuracia"] = pd.to_numeric(hist["Acuracia"], errors="coerce")
            hist = hist.dropna().sort_values("Dia")

            c1, c2 = st.columns(2)
            c1.metric("Registros", len(hist))
            c2.metric("Último dia lançado", int(hist["Dia"].max()))

            st.plotly_chart(grafico_evolucao(hist), use_container_width=True)
            st.dataframe(hist, use_container_width=True)
        else:
            st.info("Ainda não há registros de evolução.")

    # =====================================================
    # ABA 4 - PARETO
    # =====================================================
    with abas[3]:
        st.subheader("Pareto dos Temas")

        fig_pareto, tabela_pareto = grafico_pareto(st.session_state.dados)
        st.plotly_chart(fig_pareto, use_container_width=True)

        exibir = tabela_pareto[[
            "Tema", "Questões", "Acertos", "Erro", "Acurácia", "Percentual Acumulado"
        ]].copy()

        st.dataframe(exibir, use_container_width=True)

    # =====================================================
    # ABA 5 - APROVAÇÃO
    # =====================================================
    with abas[4]:
        st.subheader("Estimativa de Aprovação")

        _, ac_global, criticos, consistencia, score, chance = calcular_metricas(st.session_state.dados)
        previsao = prever_tendencia(st.session_state.historico)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Acurácia global", f"{ac_global * 100:.1f}%")
        c2.metric("Temas críticos", f"{criticos * 100:.1f}%")
        c3.metric("Consistência", f"{consistencia * 100:.1f}%")
        c4.metric("Chance atual", f"{chance:.0f}%")

        st.plotly_chart(grafico_chance(chance), use_container_width=True)

        if previsao is not None:
            st.markdown(
                f"""
                <div class="highlight-box">
                    <h3>📈 Tendência projetada até o dia 60</h3>
                    <p style="font-size:1.2rem; margin:0;">{previsao * 100:.1f}% de acurácia projetada</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info("São necessários pelo menos 5 registros no histórico para projetar tendência.")

        st.write(
            f"Score = (0.55 × {ac_global:.3f}) + "
            f"(0.30 × {criticos:.3f}) + "
            f"(0.15 × {consistencia:.3f}) = {score:.3f}"
        )

    # =====================================================
    # ABA 6 - DECISÃO
    # =====================================================
    with abas[5]:
        st.subheader("Decisão Inteligente de Estudo")

        df_dec = preparar_df(st.session_state.dados).copy()
        df_dec["Ação"] = df_dec["Acurácia"].apply(classificar_tema)
        df_dec["Prioridade"] = df_dec.apply(calcular_prioridade, axis=1)
        df_dec = df_dec.sort_values(by="Prioridade", ascending=False).reset_index(drop=True)

        st.dataframe(
            df_dec[["Tema", "Questões", "Acertos", "Erro", "Acurácia", "Ação", "Prioridade"]],
            use_container_width=True
        )

        st.markdown("### Top 10 prioridades atuais")
        for i, tema in enumerate(df_dec.head(10)["Tema"].tolist(), start=1):
            st.write(f"{i}. {tema}")


if __name__ == "__main__":
    main()