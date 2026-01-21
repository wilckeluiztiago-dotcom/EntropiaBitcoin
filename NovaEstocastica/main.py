# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
    MODELO DE PREVISÃO DE BITCOIN BASEADO EM DINÂMICA ESTOCÁSTICA MAXENT
═══════════════════════════════════════════════════════════════════════════════

Autor: Luiz Tiago Wilcke
Data: Janeiro 2026


Descrição:
    Este modelo implementa uma abordagem inovadora para previsão de preços do Bitcoin
    baseada no Princípio da Máxima Entropia (MaxEnt) aplicado ao espaço de ação.
    
    A teoria propõe que o propagador de transição p(b|a) é dado por:
        p(b|a) = ∫ dA g(A,b) exp(-ηA)
    
    onde:
        - g(A,b) é a densidade de estados com ação A
        - η = 1/T_info é o multiplicador de Lagrange
        - T_info é a "temperatura de informação" do mercado

═══════════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Adicionar diretório ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Importar módulos do projeto
from src.config import PARAMETROS, configurar_numpy, validar_parametros
from src.dados_bitcoin import ColetorDadosBitcoin, carregar_dados_bitcoin
from src.entropia_shannon import CalculadorEntropia, EntropiaTemporal
from src.densidade_estados import DensidadeEstados, DensidadeEstadosMercado
from src.propagador_estocastico import PropagadorMaxEnt, PropagadorWiener, criar_propagador
from src.acao_mercado import AcaoMercado, AcaoMercadoAdaptativa, AcaoLivre
from src.temperatura_informacao import TemperaturaInformacaoDinamica, RegimeTemperatura
from src.simulacao_monte_carlo import SimuladorMonteCarlo, AnaliseCenarios
from src.modelo_previsao import ModeloPrevisaoMaxEnt, executar_previsao_bitcoin
from src.validacao import ValidadorModelo, ValidacaoCruzada
from src.visualizacao import VisualizadorModelo, gerar_todos_graficos


def imprimir_cabecalho():
    """Imprime cabeçalho do programa."""
    print("=" * 70)
    print()
    print("   MODELO DE PREVISÃO DE BITCOIN - DINÂMICA ESTOCÁSTICA MAXENT")
    print()
    print("   Autor: Luiz Tiago Wilcke")
    print()
    print("=" * 70)
    print()


def executar_pipeline_completo():
    """
    Executa o pipeline completo de previsão:
    1. Carregar e processar dados
    2. Calibrar modelo
    3. Gerar previsões
    4. Gerar gráficos
    5. Salvar resultados numéricos
    """
    imprimir_cabecalho()
    
    # Configuração
    configurar_numpy()
    print("✓ Configurações carregadas")
    
    if not validar_parametros():
        print("✗ Erro na validação de parâmetros")
        return
    print("✓ Parâmetros validados\n")
    
    # =========================================================================
    # ETAPA 1: CARREGAR DADOS
    # =========================================================================
    print("=" * 50)
    print("ETAPA 1: CARREGANDO DADOS DO BITCOIN")
    print("=" * 50)
    
    coletor = ColetorDadosBitcoin()
    dados_brutos = coletor.coletar_dados_yahoo()
    dados = coletor.processar_dados()
    
    estatisticas = coletor.obter_estatisticas_descritivas()
    
    print("\n--- Estatísticas dos Dados ---")
    print(f"  Período: {dados.index[0].strftime('%Y-%m-%d')} a {dados.index[-1].strftime('%Y-%m-%d')}")
    print(f"  Observações: {estatisticas['numero_observacoes']}")
    print(f"  Preço atual: ${estatisticas['preco_atual']:,.2f}")
    print(f"  Retorno anualizado: {estatisticas['retorno_anualizado']*100:.1f}%")
    print(f"  Volatilidade anualizada: {estatisticas['volatilidade_anualizada']*100:.1f}%")
    print(f"  Sharpe Ratio: {estatisticas['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {estatisticas['max_drawdown']*100:.1f}%")
    
    # =========================================================================
    # ETAPA 2: ANÁLISE DE ENTROPIA
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 2: ANÁLISE DE ENTROPIA DE SHANNON")
    print("=" * 50)
    
    calc_entropia = CalculadorEntropia()
    retornos = dados['retorno_log'].dropna().values
    
    entropia = calc_entropia.entropia_shannon(retornos)
    eficiencia = calc_entropia.eficiencia_entropica(retornos)
    
    print(f"\n  Entropia de Shannon: {entropia:.4f} nats")
    print(f"  Eficiência Entrópica: {eficiencia:.2%}")
    print(f"  Negentropia (vs Gaussiana): {calc_entropia.entropia_relativa_gaussiana(retornos):.4f}")
    
    # Entropia temporal
    ent_temporal = EntropiaTemporal()
    entropias_moveis = ent_temporal.entropia_movel(retornos)
    
    print(f"\n  Entropia móvel (média): {np.nanmean(entropias_moveis):.4f}")
    print(f"  Entropia móvel (std): {np.nanstd(entropias_moveis):.4f}")
    
    # =========================================================================
    # ETAPA 3: TEMPERATURA DE INFORMAÇÃO
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 3: TEMPERATURA DE INFORMAÇÃO")
    print("=" * 50)
    
    temp_calc = TemperaturaInformacaoDinamica()
    temperaturas = temp_calc.serie_temperatura_dinamica(
        retornos,
        dados['volume'].values,
        dados['fechamento'].values
    )
    
    temperatura_atual = temperaturas[-1]
    eta_atual = 1.0 / (temperatura_atual + 1e-10)
    
    print(f"\n  T_info atual: {temperatura_atual:.6f}")
    print(f"  η atual (1/T): {eta_atual:.2f}")
    print(f"  T_info média: {np.nanmean(temperaturas):.6f}")
    
    # Classificar regime
    classif = RegimeTemperatura()
    regime = classif.classificar_regime(temperatura_atual, temperaturas)
    print(f"\n  Regime atual: {regime.upper()}")
    
    # =========================================================================
    # ETAPA 4: DENSIDADE DE ESTADOS
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 4: DENSIDADE DE ESTADOS g(A)")
    print("=" * 50)
    
    densidade = DensidadeEstadosMercado(
        volatilidade_base=np.std(retornos),
        volume_normalizado=dados['volume'].values[-1] / np.mean(dados['volume'].values)
    )
    
    acoes_grid = np.linspace(-2, 5, 100)
    g_A = densidade.calcular_densidade(acoes_grid)
    
    idx_max = np.argmax(g_A)
    print(f"\n  Ação mínima (pico de g): {acoes_grid[idx_max]:.4f}")
    print(f"  g(A_min): {g_A[idx_max]:.4f}")
    print(f"  Variância da densidade: {densidade.variancia:.4f}")
    
    # =========================================================================
    # ETAPA 5: SIMULAÇÃO MONTE CARLO
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 5: SIMULAÇÃO MONTE CARLO")
    print("=" * 50)
    
    simulador = SimuladorMonteCarlo(
        numero_simulacoes=PARAMETROS.numero_simulacoes,
        horizonte=PARAMETROS.horizonte_previsao
    )
    
    preco_atual = dados['fechamento'].values[-1]
    volatilidade = estatisticas['volatilidade_anualizada']
    
    print(f"\n  Preço inicial: ${preco_atual:,.2f}")
    print(f"  Horizonte: {PARAMETROS.horizonte_previsao} dias")
    print(f"  Simulações: {PARAMETROS.numero_simulacoes}")
    
    resultado_mc = simulador.simular_completo(
        preco_inicial=preco_atual,
        volatilidade=volatilidade,
        retornos_historicos=retornos,
        eta=eta_atual,
        metodo='hibrido'
    )
    
    print("\n--- Resultados Monte Carlo ---")
    for nome, valor in resultado_mc.estatisticas.items():
        if isinstance(valor, float):
            if 'prob' in nome.lower():
                print(f"  {nome}: {valor:.1%}")
            else:
                print(f"  {nome}: ${valor:,.2f}" if valor > 100 else f"  {nome}: {valor:.4f}")
    
    # =========================================================================
    # ETAPA 6: PREVISÃO FINAL
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 6: PREVISÃO FINAL DO MODELO MAXENT")
    print("=" * 50)
    
    modelo = ModeloPrevisaoMaxEnt(
        horizonte=PARAMETROS.horizonte_previsao,
        numero_simulacoes=PARAMETROS.numero_simulacoes
    )
    
    modelo.dados_processados = dados
    modelo.calibrar()
    resultado = modelo.prever(metodo_simulacao='hibrido')
    
    # =========================================================================
    # ETAPA 7: GERAR GRÁFICOS
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 7: GERANDO GRÁFICOS")
    print("=" * 50)
    
    try:
        gerar_todos_graficos(modelo, resultado)
    except Exception as e:
        print(f"  Aviso: Erro ao gerar alguns gráficos: {e}")
    
    # =========================================================================
    # ETAPA 8: SALVAR RESULTADOS NUMÉRICOS
    # =========================================================================
    print("\n" + "=" * 50)
    print("ETAPA 8: SALVANDO RESULTADOS NUMÉRICOS")
    print("=" * 50)
    
    # Criar diretório de resultados
    os.makedirs(PARAMETROS.diretorio_dados, exist_ok=True)
    
    # Salvar estatísticas
    df_stats = pd.DataFrame([estatisticas])
    df_stats.to_csv(f"{PARAMETROS.diretorio_dados}/estatisticas_dados.csv", index=False)
    print(f"  ✓ Estatísticas salvas em {PARAMETROS.diretorio_dados}/estatisticas_dados.csv")
    
    # Salvar resultados Monte Carlo
    df_mc = pd.DataFrame([resultado_mc.estatisticas])
    df_mc.to_csv(f"{PARAMETROS.diretorio_dados}/resultados_monte_carlo.csv", index=False)
    print(f"  ✓ Monte Carlo salvo em {PARAMETROS.diretorio_dados}/resultados_monte_carlo.csv")
    
    # Salvar previsão
    df_previsao = pd.DataFrame({
        'dia': range(len(resultado.serie_previsao)),
        'preco_medio': resultado.serie_previsao,
        'percentil_5': resultado.percentis['p5'],
        'percentil_25': resultado.percentis['p25'],
        'percentil_50': resultado.percentis['p50'],
        'percentil_75': resultado.percentis['p75'],
        'percentil_95': resultado.percentis['p95']
    })
    df_previsao.to_csv(f"{PARAMETROS.diretorio_dados}/previsao_bitcoin.csv", index=False)
    print(f"  ✓ Previsão salva em {PARAMETROS.diretorio_dados}/previsao_bitcoin.csv")
    
    # Salvar trajetórias (amostra)
    n_amostra = min(100, resultado_mc.trajetorias.shape[0])
    indices = np.random.choice(resultado_mc.trajetorias.shape[0], n_amostra, replace=False)
    df_traj = pd.DataFrame(resultado_mc.trajetorias[indices].T)
    df_traj.to_csv(f"{PARAMETROS.diretorio_dados}/trajetorias_amostra.csv", index=False)
    print(f"  ✓ Trajetórias salvas em {PARAMETROS.diretorio_dados}/trajetorias_amostra.csv")
    
    # Salvar métricas do modelo
    metricas = modelo.obter_metricas_modelo()
    df_metricas = pd.DataFrame([metricas])
    df_metricas.to_csv(f"{PARAMETROS.diretorio_dados}/metricas_modelo.csv", index=False)
    print(f"  ✓ Métricas salvas em {PARAMETROS.diretorio_dados}/metricas_modelo.csv")
    
    # =========================================================================
    # RESUMO FINAL
    # =========================================================================
    print("\n" + "=" * 70)
    print("RESUMO FINAL DA PREVISÃO")
    print("=" * 70)
    
    print(f"""
    MODELO: Dinâmica Estocástica MaxEnt
    ATIVO: Bitcoin (BTC-USD)
    DATA: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    
    ┌─────────────────────────────────────────────────────────────────┐
    │  PREÇO ATUAL:          ${preco_atual:>15,.2f}                   │
    │  HORIZONTE:            {PARAMETROS.horizonte_previsao:>15} dias                       │
    │  REGIME:               {regime.upper():>15}                          │
    ├─────────────────────────────────────────────────────────────────┤
    │  PREVISÃO ESPERADA:    ${resultado.preco_esperado:>15,.2f}                   │
    │  PREVISÃO MEDIANA:     ${resultado.preco_mediano:>15,.2f}                   │
    ├─────────────────────────────────────────────────────────────────┤
    │  IC 50%: [{resultado.intervalo_50[0]:>10,.0f} - {resultado.intervalo_50[1]:>10,.0f}]                       │
    │  IC 80%: [{resultado.intervalo_80[0]:>10,.0f} - {resultado.intervalo_80[1]:>10,.0f}]                       │
    │  IC 95%: [{resultado.intervalo_95[0]:>10,.0f} - {resultado.intervalo_95[1]:>10,.0f}]                       │
    ├─────────────────────────────────────────────────────────────────┤
    │  PROB. ALTA:           {resultado.probabilidade_alta:>15.1%}                          │
    │  PROB. QUEDA:          {resultado.probabilidade_queda:>15.1%}                          │
    ├─────────────────────────────────────────────────────────────────┤
    │  VaR 95%:              ${resultado_mc.estatisticas['VaR_95']:>15,.2f}                   │
    │  CVaR 95%:             ${resultado_mc.estatisticas['CVaR_95']:>15,.2f}                   │
    └─────────────────────────────────────────────────────────────────┘
    
    Arquivos gerados:
    - Gráficos: {PARAMETROS.diretorio_graficos}/
    - Dados: {PARAMETROS.diretorio_dados}/
    """)
    
    print("=" * 70)
    print("EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 70)
    
    return resultado, resultado_mc, estatisticas


if __name__ == "__main__":
    try:
        resultado, mc, stats = executar_pipeline_completo()
    except Exception as e:
        print(f"\nERRO: {e}")
        import traceback
        traceback.print_exc()
