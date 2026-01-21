# -*- coding: utf-8 -*-
"""
Módulo: visualizacao.py
Descrição: Geração de gráficos profissionais para o modelo de previsão.
           Visualiza todos os componentes da teoria MaxEnt.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from typing import Optional, Dict, List, Tuple
import os
from datetime import datetime, timedelta

from .config import PARAMETROS


class VisualizadorModelo:
    """
    Classe para geração de visualizações do modelo MaxEnt.
    Produz gráficos profissionais para análise e apresentação.
    """
    
    def __init__(
        self,
        diretorio_saida: str = None,
        estilo: str = None
    ):
        """
        Inicializa o visualizador.
        
        Args:
            diretorio_saida: Diretório para salvar gráficos
            estilo: Estilo do matplotlib
        """
        self.diretorio_saida = diretorio_saida or PARAMETROS.diretorio_graficos
        self.estilo = estilo or 'seaborn-v0_8-darkgrid'
        
        # Criar diretório se não existir
        os.makedirs(self.diretorio_saida, exist_ok=True)
        
        # Configurar estilo
        try:
            plt.style.use(self.estilo)
        except:
            plt.style.use('default')
        
        # Cores padrão
        self.cores = {
            'primaria': '#2196F3',
            'secundaria': '#FF9800',
            'alta': '#4CAF50',
            'baixa': '#F44336',
            'neutro': '#9E9E9E',
            'preenchimento': '#E3F2FD',
            'gradiente': ['#1976D2', '#2196F3', '#64B5F6', '#BBDEFB']
        }
        
        # Configurações de figura
        self.figsize = (PARAMETROS.largura_figura, PARAMETROS.altura_figura)
        self.dpi = PARAMETROS.dpi_figura
        
    def _salvar_figura(self, nome: str, fig=None):
        """Salva figura no diretório de saída."""
        if fig is None:
            fig = plt.gcf()
        
        caminho = os.path.join(self.diretorio_saida, f"{nome}.png")
        fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        print(f"  Gráfico salvo: {caminho}")
        plt.close(fig)
        
    def plotar_serie_temporal(
        self,
        datas: np.ndarray,
        precos: np.ndarray,
        titulo: str = "Histórico do Bitcoin",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota série temporal de preços.
        
        Args:
            datas: Array de datas
            precos: Array de preços
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(datas, precos, color=self.cores['primaria'], linewidth=1.5, label='Preço BTC')
        ax.fill_between(datas, 0, precos, alpha=0.1, color=self.cores['primaria'])
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Preço (USD)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Formatação de datas
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('01_serie_temporal_bitcoin', fig)
        
        return fig
    
    def plotar_distribuicao_retornos(
        self,
        retornos: np.ndarray,
        titulo: str = "Distribuição de Retornos",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota histograma de retornos com ajuste de distribuição.
        
        Args:
            retornos: Array de retornos
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Histograma
        n, bins, patches = ax.hist(
            retornos, bins=50, density=True,
            color=self.cores['primaria'], alpha=0.7,
            edgecolor='white', linewidth=0.5
        )
        
        # Ajuste Gaussiano
        from scipy import stats
        mu, sigma = np.mean(retornos), np.std(retornos)
        x = np.linspace(bins[0], bins[-1], 100)
        pdf_normal = stats.norm.pdf(x, mu, sigma)
        ax.plot(x, pdf_normal, 'r-', linewidth=2, label=f'Normal (μ={mu:.4f}, σ={sigma:.4f})')
        
        # Estatísticas
        curtose = stats.kurtosis(retornos)
        assimetria = stats.skew(retornos)
        
        info_text = f'Curtose: {curtose:.2f}\nAssimetria: {assimetria:.2f}'
        ax.text(0.95, 0.95, info_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('Retorno Log', fontsize=12)
        ax.set_ylabel('Densidade', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('02_distribuicao_retornos', fig)
        
        return fig
    
    def plotar_densidade_estados(
        self,
        acoes: np.ndarray,
        densidades: np.ndarray,
        titulo: str = "Densidade de Estados g(A)",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota densidade de estados no espaço de ação.
        
        Args:
            acoes: Valores de ação
            densidades: Densidade g(A)
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(acoes, densidades, color=self.cores['primaria'], linewidth=2)
        ax.fill_between(acoes, 0, densidades, alpha=0.3, color=self.cores['primaria'])
        
        # Marcar ação mínima
        idx_max = np.argmax(densidades)
        ax.axvline(x=acoes[idx_max], color=self.cores['secundaria'], 
                   linestyle='--', linewidth=1.5, label=f'A_min = {acoes[idx_max]:.2f}')
        ax.scatter([acoes[idx_max]], [densidades[idx_max]], 
                   color=self.cores['secundaria'], s=100, zorder=5)
        
        ax.set_xlabel('Ação (A)', fontsize=12)
        ax.set_ylabel('g(A)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('03_densidade_estados', fig)
        
        return fig
    
    def plotar_temperatura_informacao(
        self,
        datas: np.ndarray,
        temperaturas: np.ndarray,
        titulo: str = "Temperatura de Informação T_{info}",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota evolução da temperatura de informação.
        
        Args:
            datas: Array de datas
            temperaturas: Série de temperaturas
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1] * 1.2),
                                        height_ratios=[2, 1])
        
        # Temperatura
        ax1.plot(datas, temperaturas, color=self.cores['primaria'], linewidth=1.5)
        ax1.fill_between(datas, 0, temperaturas, alpha=0.2, color=self.cores['primaria'])
        
        # Média móvel
        janela = 21
        media_movel = np.convolve(temperaturas, np.ones(janela)/janela, mode='valid')
        datas_mm = datas[janela-1:]
        ax1.plot(datas_mm, media_movel, color=self.cores['secundaria'], 
                 linewidth=2, label='Média Móvel (21d)')
        
        ax1.set_ylabel('T_info', fontsize=12)
        ax1.set_title(titulo, fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # η = 1/T_info
        eta = 1.0 / (temperaturas + 1e-10)
        ax2.plot(datas, eta, color=self.cores['alta'], linewidth=1.5)
        ax2.fill_between(datas, 0, eta, alpha=0.2, color=self.cores['alta'])
        
        ax2.set_xlabel('Data', fontsize=12)
        ax2.set_ylabel('η = 1/T_info', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('04_temperatura_informacao', fig)
        
        return fig
    
    def plotar_entropia_mercado(
        self,
        datas: np.ndarray,
        entropias: np.ndarray,
        titulo: str = "Entropia de Shannon do Mercado",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota evolução da entropia do mercado.
        
        Args:
            datas: Array de datas
            entropias: Série de entropias
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Remover NaNs
        mask = ~np.isnan(entropias)
        datas_validas = datas[mask] if isinstance(datas, np.ndarray) else np.array(datas)[mask]
        entropias_validas = entropias[mask]
        
        ax.plot(datas_validas, entropias_validas, color=self.cores['primaria'], linewidth=1.5)
        
        # Regiões de alta/baixa entropia
        media = np.mean(entropias_validas)
        std = np.std(entropias_validas)
        
        ax.axhline(y=media, color=self.cores['neutro'], linestyle='--', 
                   label=f'Média: {media:.2f}')
        ax.axhspan(media + std, entropias_validas.max(), alpha=0.2, 
                   color=self.cores['baixa'], label='Alta Entropia')
        ax.axhspan(entropias_validas.min(), media - std, alpha=0.2, 
                   color=self.cores['alta'], label='Baixa Entropia')
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('H (nats)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('05_entropia_mercado', fig)
        
        return fig
    
    def plotar_simulacao_monte_carlo(
        self,
        trajetorias: np.ndarray,
        percentis: Dict[str, np.ndarray],
        titulo: str = "Simulação Monte Carlo",
        n_trajetorias_amostra: int = 50,
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota resultados da simulação Monte Carlo.
        
        Args:
            trajetorias: Array de trajetórias
            percentis: Dicionário com percentis
            titulo: Título do gráfico
            n_trajetorias_amostra: Número de trajetórias para plot
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        horizonte = trajetorias.shape[1]
        dias = np.arange(horizonte)
        
        # Trajetórias individuais (amostra)
        indices_amostra = np.random.choice(
            trajetorias.shape[0], 
            min(n_trajetorias_amostra, trajetorias.shape[0]),
            replace=False
        )
        
        for i in indices_amostra:
            ax.plot(dias, trajetorias[i], color=self.cores['neutro'], 
                    alpha=0.15, linewidth=0.5)
        
        # Intervalos de confiança
        if 'p5' in percentis and 'p95' in percentis:
            ax.fill_between(dias, percentis['p5'], percentis['p95'],
                           alpha=0.2, color=self.cores['primaria'], label='IC 90%')
        
        if 'p25' in percentis and 'p75' in percentis:
            ax.fill_between(dias, percentis['p25'], percentis['p75'],
                           alpha=0.3, color=self.cores['primaria'], label='IC 50%')
        
        # Mediana
        if 'p50' in percentis:
            ax.plot(dias, percentis['p50'], color=self.cores['secundaria'],
                    linewidth=2.5, label='Mediana')
        
        ax.set_xlabel('Dias', fontsize=12)
        ax.set_ylabel('Preço (USD)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('06_simulacao_monte_carlo', fig)
        
        return fig
    
    def plotar_previsao_completa(
        self,
        datas_historico: np.ndarray,
        precos_historico: np.ndarray,
        precos_previsao: np.ndarray,
        intervalos: Dict[str, Tuple[float, float]],
        titulo: str = "Previsão de Preço do Bitcoin",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota previsão completa com histórico e intervalos.
        
        Args:
            datas_historico: Datas do histórico
            precos_historico: Preços históricos
            precos_previsao: Série de previsão
            intervalos: Intervalos de confiança
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=(self.figsize[0] * 1.2, self.figsize[1]))
        
        # Histórico
        n_hist = min(90, len(precos_historico))  # Últimos 90 dias
        ax.plot(datas_historico[-n_hist:], precos_historico[-n_hist:],
                color=self.cores['primaria'], linewidth=2, label='Histórico')
        
        # Previsão
        ultima_data = datas_historico[-1] if hasattr(datas_historico[-1], 'strftime') else datetime.now()
        datas_previsao = [ultima_data + timedelta(days=i) for i in range(len(precos_previsao))]
        
        ax.plot(datas_previsao, precos_previsao,
                color=self.cores['secundaria'], linewidth=2.5, 
                linestyle='--', label='Previsão')
        
        # Intervalo de confiança final
        ultimo_dia = datas_previsao[-1]
        for nome, (inf, sup) in intervalos.items():
            if '95' in nome:
                ax.errorbar([ultimo_dia], [precos_previsao[-1]], 
                           yerr=[[precos_previsao[-1] - inf], [sup - precos_previsao[-1]]],
                           color=self.cores['secundaria'], capsize=5, capthick=2,
                           label=f'IC 95%: [{inf:,.0f} - {sup:,.0f}]')
        
        # Linha vertical na transição
        ax.axvline(x=datas_historico[-1], color=self.cores['neutro'],
                   linestyle=':', linewidth=1.5, label='Início Previsão')
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Preço (USD)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Formatação
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('07_previsao_bitcoin', fig)
        
        return fig
    
    def plotar_acoes_mercado(
        self,
        datas: np.ndarray,
        acoes: np.ndarray,
        titulo: str = "Ação de Mercado A(t)",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota série temporal de ação de mercado.
        
        Args:
            datas: Array de datas
            acoes: Série de ações
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Remover NaNs
        mask = ~np.isnan(acoes)
        datas_validas = datas[mask] if isinstance(datas, np.ndarray) else np.array(datas)[mask]
        acoes_validas = acoes[mask]
        
        ax.plot(datas_validas, acoes_validas, color=self.cores['primaria'], linewidth=1)
        ax.fill_between(datas_validas, 0, acoes_validas, alpha=0.3, color=self.cores['primaria'])
        
        # Destacar picos
        limiar = np.percentile(acoes_validas, 95)
        picos = acoes_validas > limiar
        indices_picos = np.where(picos)[0]
        if len(indices_picos) > 0:
            ax.scatter(datas_validas[indices_picos], acoes_validas[indices_picos],
                      color=self.cores['baixa'], s=50, zorder=5, label='Picos de Ação')
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Ação A(t)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('08_acao_mercado', fig)
        
        return fig
    
    def plotar_volatilidade(
        self,
        datas: np.ndarray,
        volatilidades: np.ndarray,
        titulo: str = "Volatilidade Realizada",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Plota volatilidade ao longo do tempo.
        
        Args:
            datas: Array de datas
            volatilidades: Série de volatilidades
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Remover NaNs
        mask = ~np.isnan(volatilidades)
        datas_validas = datas[mask] if isinstance(datas, np.ndarray) else np.array(datas)[mask]
        vol_validas = volatilidades[mask] * 100  # Percentual
        
        ax.plot(datas_validas, vol_validas, color=self.cores['primaria'], linewidth=1.5)
        ax.fill_between(datas_validas, 0, vol_validas, alpha=0.3, color=self.cores['primaria'])
        
        # Média
        media = np.mean(vol_validas)
        ax.axhline(y=media, color=self.cores['secundaria'], linestyle='--',
                   linewidth=1.5, label=f'Média: {media:.1f}%')
        
        ax.set_xlabel('Data', fontsize=12)
        ax.set_ylabel('Volatilidade Anualizada (%)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('09_volatilidade', fig)
        
        return fig
    
    def plotar_comparacao_modelos(
        self,
        dias: np.ndarray,
        precos_gbm: np.ndarray,
        precos_maxent: np.ndarray,
        titulo: str = "Comparação GBM vs MaxEnt",
        salvar: bool = True
    ) -> plt.Figure:
        """
        Compara trajetórias de modelos GBM e MaxEnt.
        
        Args:
            dias: Eixo temporal
            precos_gbm: Trajetória GBM
            precos_maxent: Trajetória MaxEnt
            titulo: Título do gráfico
            salvar: Se True, salva o gráfico
            
        Returns:
            Figura matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(dias, precos_gbm, color=self.cores['primaria'], 
                linewidth=2, label='GBM (Browniano)')
        ax.plot(dias, precos_maxent, color=self.cores['secundaria'],
                linewidth=2, label='MaxEnt (Este Modelo)')
        
        ax.set_xlabel('Dias', fontsize=12)
        ax.set_ylabel('Preço (USD)', fontsize=12)
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            self._salvar_figura('10_comparacao_modelos', fig)
        
        return fig


def gerar_todos_graficos(modelo, resultado_previsao):
    """
    Gera todos os gráficos do modelo.
    
    Args:
        modelo: Instância do ModeloPrevisaoMaxEnt
        resultado_previsao: ResultadoPrevisao
    """
    print("\nGerando gráficos...")
    
    viz = VisualizadorModelo()
    df = modelo.dados_processados
    
    # 1. Série temporal
    viz.plotar_serie_temporal(
        df.index.values,
        df['fechamento'].values
    )
    
    # 2. Distribuição de retornos
    viz.plotar_distribuicao_retornos(df['retorno_log'].dropna().values)
    
    # 3. Densidade de estados
    from .densidade_estados import DensidadeEstados
    densidade = DensidadeEstados()
    acoes = np.linspace(-2, 5, 200)
    g_A = densidade.calcular_densidade(acoes)
    viz.plotar_densidade_estados(acoes, g_A)
    
    # 4. Temperatura de informação
    from .temperatura_informacao import TemperaturaInformacaoDinamica
    temp = TemperaturaInformacaoDinamica()
    temperaturas = temp.serie_temperatura_dinamica(
        df['retorno_log'].values,
        df['volume'].values,
        df['fechamento'].values
    )
    viz.plotar_temperatura_informacao(df.index.values, temperaturas)
    
    # 5. Entropia
    from .entropia_shannon import EntropiaTemporal
    ent = EntropiaTemporal()
    entropias = ent.entropia_movel(df['retorno_log'].values)
    viz.plotar_entropia_mercado(df.index.values, entropias)
    
    # 6. Simulação Monte Carlo
    if resultado_previsao.simulacao:
        viz.plotar_simulacao_monte_carlo(
            resultado_previsao.simulacao.trajetorias,
            resultado_previsao.percentis
        )
    
    # 7. Previsão
    viz.plotar_previsao_completa(
        df.index.values,
        df['fechamento'].values,
        resultado_previsao.serie_previsao,
        {'ic_95': resultado_previsao.intervalo_95}
    )
    
    # 8. Ação de mercado
    from .acao_mercado import AcaoMercadoAdaptativa
    acao = AcaoMercadoAdaptativa()
    acoes_serie = acao.calcular_acao_com_memoria(
        df['fechamento'].values,
        df['volume'].values
    )
    viz.plotar_acoes_mercado(df.index.values, acoes_serie)
    
    # 9. Volatilidade
    viz.plotar_volatilidade(df.index.values, df['volatilidade_realizada'].values)
    
    print("\nTodos os gráficos foram gerados com sucesso!")


if __name__ == "__main__":
    print("=== Teste do Módulo de Visualização ===\n")
    
    # Gerar dados de teste
    np.random.seed(42)
    n = 252
    datas = np.arange(n)
    precos = 50000 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, n)))
    
    viz = VisualizadorModelo()
    
    # Teste básico
    fig = viz.plotar_serie_temporal(datas, precos, salvar=False)
    plt.show()
    
    print("Visualização testada com sucesso!")
