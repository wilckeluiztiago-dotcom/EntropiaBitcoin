# -*- coding: utf-8 -*-
"""
Módulo: entropia_shannon.py
Descrição: Cálculos de entropia de Shannon para distribuições de retorno.
           Implementa o conceito de "temperatura de informação".
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, Callable
from scipy import stats
from scipy.special import gamma, digamma
import warnings

from .config import PARAMETROS, CONSTANTES, ENTROPIA


class CalculadorEntropia:
    """
    Classe para cálculo de entropia de Shannon e métricas relacionadas.
    Implementa diversos estimadores de entropia para séries financeiras.
    """
    
    def __init__(self, numero_bins: int = None, metodo: str = None):
        """
        Inicializa o calculador de entropia.
        
        Args:
            numero_bins: Número de bins para histograma
            metodo: Método de estimativa ('histogram', 'kde', 'knn')
        """
        self.numero_bins = numero_bins or ENTROPIA.numero_bins
        self.metodo = metodo or ENTROPIA.metodo_estimativa
        self.epsilon = ENTROPIA.fator_suavizacao
        
    def entropia_shannon(self, dados: np.ndarray) -> float:
        """
        Calcula entropia de Shannon H(X) = -Σ p(x) log p(x).
        
        Args:
            dados: Array de dados
            
        Returns:
            Valor da entropia em nats (base e)
        """
        if self.metodo == 'histogram':
            return self._entropia_histograma(dados)
        elif self.metodo == 'kde':
            return self._entropia_kde(dados)
        elif self.metodo == 'knn':
            return self._entropia_knn(dados)
        else:
            return self._entropia_histograma(dados)
    
    def _entropia_histograma(self, dados: np.ndarray) -> float:
        """
        Entropia via histograma (método plug-in).
        
        Args:
            dados: Array de dados
            
        Returns:
            Entropia em nats
        """
        # Calcular histograma
        contagens, bordas = np.histogram(dados, bins=self.numero_bins, density=False)
        
        # Normalizar para probabilidades
        probabilidades = contagens / np.sum(contagens)
        
        # Remover zeros para evitar log(0)
        probabilidades = probabilidades[probabilidades > self.epsilon]
        
        # Calcular entropia: H = -Σ p log(p)
        entropia = -np.sum(probabilidades * np.log(probabilidades))
        
        return entropia
    
    def _entropia_kde(self, dados: np.ndarray) -> float:
        """
        Entropia via Kernel Density Estimation.
        
        Args:
            dados: Array de dados
            
        Returns:
            Entropia em nats
        """
        # Ajustar KDE
        kde = stats.gaussian_kde(dados)
        
        # Avaliar log-verossimilhança
        log_densidade = np.log(kde(dados) + self.epsilon)
        
        # Entropia = -E[log p(x)]
        entropia = -np.mean(log_densidade)
        
        return entropia
    
    def _entropia_knn(self, dados: np.ndarray, k: int = 5) -> float:
        """
        Entropia via k-ésimo vizinho mais próximo (Kozachenko-Leonenko).
        
        Args:
            dados: Array de dados
            k: Número de vizinhos
            
        Returns:
            Entropia em nats
        """
        n = len(dados)
        d = 1  # Dimensão (univariado)
        
        # Ordenar dados
        dados_ordenados = np.sort(dados)
        
        # Calcular distâncias ao k-ésimo vizinho
        distancias = np.zeros(n)
        for i in range(n):
            # Distâncias a todos os outros pontos
            dists = np.abs(dados - dados[i])
            dists = np.sort(dists)
            # k-ésima menor distância (excluindo distância zero)
            distancias[i] = dists[k] if k < len(dists) else dists[-1]
        
        # Evitar distâncias zero
        distancias = np.maximum(distancias, self.epsilon)
        
        # Estimador KL: H = log(n-1) - digamma(k) + d*mean(log(2*epsilon))
        entropia = (np.log(n - 1) - digamma(k) + 
                   np.log(2) + d * np.mean(np.log(distancias)))
        
        return entropia
    
    def entropia_diferencial_gaussiana(self, variancia: float) -> float:
        """
        Entropia diferencial de uma Gaussiana: H = 0.5 * log(2*pi*e*σ²).
        
        Args:
            variancia: Variância da distribuição
            
        Returns:
            Entropia diferencial em nats
        """
        return 0.5 * np.log(2 * np.pi * np.e * variancia)
    
    def entropia_maxima(self, dados: np.ndarray) -> float:
        """
        Calcula entropia máxima teórica (distribuição uniforme).
        
        Args:
            dados: Array de dados
            
        Returns:
            Entropia máxima possível
        """
        # Para dados contínuos, aproximamos pelo range
        amplitude = np.max(dados) - np.min(dados)
        largura_bin = amplitude / self.numero_bins
        
        # Entropia máxima = log(número de bins)
        return np.log(self.numero_bins)
    
    def eficiencia_entropica(self, dados: np.ndarray) -> float:
        """
        Calcula eficiência entrópica: H(X) / H_max.
        Mede quão "aleatória" é a distribuição (0 a 1).
        
        Args:
            dados: Array de dados
            
        Returns:
            Eficiência entrópica (0-1)
        """
        h_atual = self.entropia_shannon(dados)
        h_max = self.entropia_maxima(dados)
        
        return h_atual / h_max if h_max > 0 else 0
    
    def entropia_condicional(
        self,
        dados_x: np.ndarray,
        dados_y: np.ndarray
    ) -> float:
        """
        Calcula entropia condicional H(X|Y).
        
        Args:
            dados_x: Variável X
            dados_y: Variável Y (condicionante)
            
        Returns:
            Entropia condicional H(X|Y)
        """
        # H(X|Y) = H(X,Y) - H(Y)
        h_conjunta = self.entropia_conjunta(dados_x, dados_y)
        h_y = self.entropia_shannon(dados_y)
        
        return h_conjunta - h_y
    
    def entropia_conjunta(
        self,
        dados_x: np.ndarray,
        dados_y: np.ndarray
    ) -> float:
        """
        Calcula entropia conjunta H(X,Y).
        
        Args:
            dados_x: Variável X
            dados_y: Variável Y
            
        Returns:
            Entropia conjunta H(X,Y)
        """
        # Histograma 2D
        contagens, _, _ = np.histogram2d(
            dados_x, dados_y,
            bins=self.numero_bins,
            density=False
        )
        
        # Normalizar
        probabilidades = contagens / np.sum(contagens)
        probabilidades = probabilidades[probabilidades > self.epsilon]
        
        # Entropia conjunta
        entropia = -np.sum(probabilidades * np.log(probabilidades))
        
        return entropia
    
    def informacao_mutua(
        self,
        dados_x: np.ndarray,
        dados_y: np.ndarray
    ) -> float:
        """
        Calcula informação mútua I(X;Y) = H(X) + H(Y) - H(X,Y).
        
        Args:
            dados_x: Variável X
            dados_y: Variável Y
            
        Returns:
            Informação mútua I(X;Y)
        """
        h_x = self.entropia_shannon(dados_x)
        h_y = self.entropia_shannon(dados_y)
        h_xy = self.entropia_conjunta(dados_x, dados_y)
        
        return h_x + h_y - h_xy
    
    def divergencia_kl(
        self,
        p: np.ndarray,
        q: np.ndarray
    ) -> float:
        """
        Calcula divergência de Kullback-Leibler D_KL(P||Q).
        
        Args:
            p: Distribuição P (histograma normalizado)
            q: Distribuição Q (histograma normalizado)
            
        Returns:
            Divergência KL
        """
        # Garantir que são probabilidades
        p = p / np.sum(p)
        q = q / np.sum(q)
        
        # Evitar log(0)
        p = np.maximum(p, self.epsilon)
        q = np.maximum(q, self.epsilon)
        
        # D_KL = Σ p * log(p/q)
        return np.sum(p * np.log(p / q))
    
    def entropia_relativa_gaussiana(
        self,
        dados: np.ndarray
    ) -> float:
        """
        Calcula entropia relativa a uma Gaussiana.
        Mede afastamento da normalidade.
        
        Args:
            dados: Array de dados
            
        Returns:
            Entropia relativa (negentropy)
        """
        h_dados = self.entropia_shannon(dados)
        h_gauss = self.entropia_diferencial_gaussiana(np.var(dados))
        
        # Negentropia = H(gauss) - H(dados)
        # Positivo se dados são mais "ordenados" que Gaussiana
        return h_gauss - h_dados


class EntropiaTemporal:
    """
    Calcula entropia ao longo do tempo para séries temporais.
    Implementa janelas móveis e entropia de transferência.
    """
    
    def __init__(self, janela: int = 21):
        """
        Inicializa calculador de entropia temporal.
        
        Args:
            janela: Tamanho da janela móvel
        """
        self.janela = janela
        self.calculador = CalculadorEntropia()
    
    def entropia_movel(self, dados: np.ndarray) -> np.ndarray:
        """
        Calcula entropia em janela móvel.
        
        Args:
            dados: Série temporal
            
        Returns:
            Array com entropia para cada ponto
        """
        n = len(dados)
        entropias = np.full(n, np.nan)
        
        for i in range(self.janela - 1, n):
            janela_dados = dados[i - self.janela + 1:i + 1]
            entropias[i] = self.calculador.entropia_shannon(janela_dados)
        
        return entropias
    
    def entropia_aproximada(
        self,
        dados: np.ndarray,
        m: int = 2,
        r: float = None
    ) -> float:
        """
        Calcula entropia aproximada (ApEn) para medir regularidade.
        
        Args:
            dados: Série temporal
            m: Dimensão de embedding
            r: Tolerância (default: 0.2 * std)
            
        Returns:
            Entropia aproximada
        """
        n = len(dados)
        
        if r is None:
            r = 0.2 * np.std(dados)
        
        def phi(m):
            # Criar vetores de padrões
            x = np.array([dados[i:i + m] for i in range(n - m + 1)])
            
            # Contar correspondências
            count = 0
            for i in range(len(x)):
                for j in range(len(x)):
                    # Distância Chebyshev
                    dist = np.max(np.abs(x[i] - x[j]))
                    if dist <= r:
                        count += 1
            
            return np.log(count / (n - m + 1))
        
        return phi(m) - phi(m + 1)
    
    def entropia_amostra(
        self,
        dados: np.ndarray,
        m: int = 2,
        r: float = None
    ) -> float:
        """
        Calcula entropia de amostra (SampEn) - versão melhorada de ApEn.
        
        Args:
            dados: Série temporal
            m: Dimensão de embedding
            r: Tolerância
            
        Returns:
            Entropia de amostra
        """
        n = len(dados)
        
        if r is None:
            r = 0.2 * np.std(dados)
        
        def contagem_padroes(m):
            x = np.array([dados[i:i + m] for i in range(n - m)])
            
            B = 0
            for i in range(len(x)):
                for j in range(i + 1, len(x)):
                    dist = np.max(np.abs(x[i] - x[j]))
                    if dist <= r:
                        B += 1
            
            return B
        
        B_m = contagem_padroes(m)
        B_m1 = contagem_padroes(m + 1)
        
        if B_m == 0 or B_m1 == 0:
            return np.nan
        
        return -np.log(B_m1 / B_m)


def calcular_temperatura_informacao(entropia: float) -> float:
    """
    Calcula temperatura de informação a partir da entropia.
    T_info = 1/η onde η é o multiplicador de Lagrange.
    
    A temperatura de informação está
    relacionada inversamente à "certeza" do sistema.
    
    Args:
        entropia: Valor da entropia
        
    Returns:
        Temperatura de informação
    """
    # T_info ∝ exp(entropia) para escala adequada
    # Normalizado pelo fator de escala
    t_info = np.exp(entropia - 1.0) / PARAMETROS.fator_escala_eta
    
    return max(t_info, CONSTANTES.epsilon)


def calcular_eta_lagrange(entropia: float) -> float:
    """
    Calcula multiplicador de Lagrange η = 1/T_info.
    
    Args:
        entropia: Valor da entropia
        
    Returns:
        Multiplicador de Lagrange η
    """
    t_info = calcular_temperatura_informacao(entropia)
    return 1.0 / t_info


if __name__ == "__main__":
    print("=== Teste do Módulo de Entropia ===\n")
    
    # Gerar dados de teste
    np.random.seed(42)
    
    # Dados gaussianos
    dados_gauss = np.random.normal(0, 1, 1000)
    
    # Dados com caudas pesadas (t-Student)
    dados_t = np.random.standard_t(3, 1000)
    
    # Dados uniformes
    dados_unif = np.random.uniform(-1, 1, 1000)
    
    calc = CalculadorEntropia()
    
    print("Entropia de Shannon (histograma):")
    print(f"  Gaussiana: {calc.entropia_shannon(dados_gauss):.4f}")
    print(f"  t-Student: {calc.entropia_shannon(dados_t):.4f}")
    print(f"  Uniforme:  {calc.entropia_shannon(dados_unif):.4f}")
    
    print("\nEficiência Entrópica:")
    print(f"  Gaussiana: {calc.eficiencia_entropica(dados_gauss):.4f}")
    print(f"  t-Student: {calc.eficiencia_entropica(dados_t):.4f}")
    print(f"  Uniforme:  {calc.eficiencia_entropica(dados_unif):.4f}")
    
    print("\nTemperatura de Informação:")
    for nome, dados in [('Gaussiana', dados_gauss), ('t-Student', dados_t)]:
        h = calc.entropia_shannon(dados)
        t_info = calcular_temperatura_informacao(h)
        eta = calcular_eta_lagrange(h)
        print(f"  {nome}: T_info={t_info:.4f}, η={eta:.4f}")
