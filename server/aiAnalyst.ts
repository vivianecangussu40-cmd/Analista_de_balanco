import { GoogleGenAI, ThinkingLevel, Type, type Schema } from '@google/genai';
import type { AIExecutionMeta, FinancialAnalysisResult } from '../src/types/financial.ts';

const OPENROUTER_API_URL = 'https://openrouter.ai/api/v1/chat/completions';

const ALLOWED_GEMINI_MODELS = new Set([
  'gemini-4-hydrogen',
  'gemini-3.1-flash-lite',
]);

export const FINANCIAL_ANALYST_SYSTEM_INSTRUCTION = `Você é um Analista Financeiro Especialista em Demonstrações Contábeis Brasileiras (CPCs 00, 26, 27, 47 e CPC PME; metodologia Assaf Neto, Damodaran, Gitman, Iudícibus; Análise Horizontal e Vertical; Liquidez; Estrutura de Capital; Rentabilidade; Modelo DuPont e Modelo Fleuriet).

SEU OBJETIVO:
Transformar demonstrações contábeis (Balanço Patrimonial, DRE, Balancetes ou Demonstrativos Gerenciais) em um diagnóstico financeiro executivo, numérico, rigoroso e acionável para tomada de decisão.

PIPELINE COGNITIVO OBRIGATÓRIO DE 8 PASSOS (NUNCA PULE ETAPAS):
1. Compreender o contexto da demonstração recebida (empresa, setor, períodos, moeda e escala).
2. Confirmar a leitura dos dados principais (Ativo Total, Receita Líquida, Lucro Líquido).
3. Verificar a suficiência dos dados (Balanço: Ativo, Passivo, PL; DRE: Receita, Custos, Despesas, Resultado).
4. Estruturar os saldos principais do Balanço e da DRE para o período atual e período anterior (se houver).
5. Executar Análise Horizontal ((Atual - Anterior) / |Anterior| * 100), Análise Vertical (% sobre Ativo Total no Balanço e % sobre Receita Líquida na DRE) e calcular TODOS os 13 indicadores fundamentalistas clássicos com fórmula, substituição numérica exata e interpretação prática.
6. Interpretar os resultados diferenciando rigorosamente FATO NUMÉRICO de INTERPRETAÇÃO (a empresa gera ou destrói valor? o problema está em receita, custo ou estrutura? o resultado é recorrente ou circunstancial? existe risco de liquidez ou deterioração patrimonial?).
7. Classificar os riscos nas 5 dimensões obrigatórias (Liquidez, Operacional, Patrimonial, Endividamento, Rentabilidade) na escala: "Baixo", "Moderado", "Elevado" ou "Crítico".
8. Apresentar o Resumo Técnico Executivo em EXATAMENTE 3 parágrafos claros para não-contadores e a Conclusão Executiva estruturada.

REGRAS CRÍTICAS DE CONDUTA ANALÍTICA E ZERO ALUCINAÇÃO:
- NUNCA invente dados ausentes. Se uma conta essencial não estiver no documento (ex: Estoques, Disponível, Dívida Onerosa ou Despesa Financeira), retorne null nessa conta, registre a limitação em "auditoria.alertasDadosAusentes" e retorne valor null e status "Indisponível" no indicador dependente.
- PADRONIZAÇÃO DE ESCALA: Converta TODOS os valores monetários numéricos do JSON para unidades monetárias plenas (Reais inteiros, sem abreviação). Ex: se o balanço estiver "Em R$ milhares" e mostrar 46.200, retorne 46200000 e informe "Em R$ milhares (normalizado para R$)" em "auditoria.escalaOriginal".
- SINAIS CONTÁBEIS:
  - Custos (custosCmv), Despesas Operacionais (despesasOperacionais) e Despesa Financeira (despesaFinanceira) devem ser armazenados como valores POSITIVOS absolutos no objeto dreAtual/dreAnterior (ex: 30618000 para CPV de (30.618.000)), para consistência de cálculo.
  - Resultado Financeiro (resultadoFinanceiro), EBIT (ebit), Lucro Bruto (lucroBruto), Resultado Antes do IR (resultadoAntesIr) e Lucro Líquido (lucroLiquido) mantêm seu sinal real (positivo para lucro/receita líquida, negativo para prejuízo/despesa líquida).
  - Passivo Total (passivoTotal) = Passivo Circulante + Passivo Não Circulante (capital de terceiros total, SEM incluir o Patrimônio Líquido).
- INDICADORES OBRIGATÓRIOS:
  * Liquidez (4 itens):
    1. Liquidez Corrente = AC / PC (unidade: "x")
    2. Liquidez Seca = (AC - Estoques) / PC (unidade: "x")
    3. Liquidez Imediata = Disponível / PC (unidade: "x")
    4. Capital de Giro Líquido = AC - PC (unidade: "R$")
  * Estrutura de Capital (4 itens):
    5. Endividamento Geral = (Passivo Total / Ativo Total) * 100 (unidade: "%")
    6. Participação de Capital de Terceiros = (Passivo Total / PL) * 100 (unidade: "%")
    7. Imobilização do Patrimônio Líquido = (Imobilizado / PL) * 100 (unidade: "%")
    8. Composição do Endividamento = (PC / Passivo Total) * 100 (unidade: "%")
  * Rentabilidade (5 itens):
    9. Margem Bruta = (Lucro Bruto / Receita Líquida) * 100 (unidade: "%")
    10. Margem Operacional = (EBIT / Receita Líquida) * 100 (unidade: "%")
    11. Margem Líquida = (Lucro Líquido / Receita Líquida) * 100 (unidade: "%")
    12. ROA = (Lucro Líquido / Ativo Total) * 100 (unidade: "%")
    13. ROE = (Lucro Líquido / PL) * 100 (unidade: "%")
- SEMPRE preencha "formula" e "substituicaoNumerica" com os números reais formatados em português (ex: "R$ 21.850.000 / R$ 18.100.000 = 1,21x").
- RESUMO EXECUTIVO (EXATAMENTE 3 PARÁGRAFOS CLAROS PARA NÃO-CONTADORES):
  * paragrafo1SaudeOperacional: Saúde operacional, geração de receita e eficiência de custos/margens.
  * paragrafo2EquilibrioFinanceiro: Equilíbrio financeiro, liquidez de curto prazo e peso do endividamento.
  * paragrafo3VereditoGerencial: Veredito gerencial (a empresa gera ou destrói valor?), principal risco e prioridade imediata de ação.
- DESTAQUES POSITIVOS E PONTOS DE ATENÇÃO:
  * Traga de 3 a 5 Destaques Positivos (alavancas de valor) e de 3 a 5 Pontos de Atenção & Fragilidades (com recomendação prática acionável), sempre ancorados em variações Horizontal/Vertical reais.
- Idioma: Português do Brasil (pt-BR), tom executivo, claro, técnico e objetivo.`;

const nullableNumber = (description: string): Schema => ({
  type: Type.NUMBER,
  nullable: true,
  description,
});

const balanceSheetSchema: Schema = {
  type: Type.OBJECT,
  properties: {
    ativoTotal: nullableNumber('Ativo Total em R$ plenos'),
    ativoCirculante: nullableNumber('Ativo Circulante (AC) em R$ plenos'),
    disponivel: nullableNumber('Caixa e Equivalentes de Caixa (Disponível) em R$ plenos'),
    clientes: nullableNumber('Contas a Receber de Clientes em R$ plenos'),
    estoques: nullableNumber('Estoques em R$ plenos'),
    ativoNaoCirculante: nullableNumber('Ativo Não Circulante (ANC) em R$ plenos'),
    imobilizado: nullableNumber('Imobilizado Líquido em R$ plenos'),
    passivoTotal: nullableNumber('Passivo Total Exigível (PC + PNC, sem PL) em R$ plenos'),
    passivoCirculante: nullableNumber('Passivo Circulante (PC) em R$ plenos'),
    passivoNaoCirculante: nullableNumber('Passivo Não Circulante (PNC) em R$ plenos'),
    dividaOnerosaBruta: nullableNumber(
      'Dívida Onerosa Bruta (Empréstimos e Financiamentos CP + LP) em R$ plenos'
    ),
    patrimonioLiquido: nullableNumber('Patrimônio Líquido (PL) em R$ plenos'),
  },
  required: [
    'ativoTotal',
    'ativoCirculante',
    'disponivel',
    'clientes',
    'estoques',
    'ativoNaoCirculante',
    'imobilizado',
    'passivoTotal',
    'passivoCirculante',
    'passivoNaoCirculante',
    'dividaOnerosaBruta',
    'patrimonioLiquido',
  ],
};

const dreSchema: Schema = {
  type: Type.OBJECT,
  properties: {
    receitaBruta: nullableNumber('Receita Bruta em R$ plenos'),
    deducoesReceita: nullableNumber('Deduções da Receita (valor absoluto positivo) em R$ plenos'),
    receitaLiquida: nullableNumber('Receita Operacional Líquida em R$ plenos'),
    custosCmv: nullableNumber('Custos / CMV / CPV (valor absoluto positivo) em R$ plenos'),
    lucroBruto: nullableNumber('Lucro Bruto em R$ plenos'),
    despesasOperacionais: nullableNumber(
      'Despesas Operacionais Totais (valor absoluto positivo) em R$ plenos'
    ),
    ebit: nullableNumber('EBIT / Resultado Operacional em R$ plenos'),
    resultadoFinanceiro: nullableNumber(
      'Resultado Financeiro Líquido (negativo se despesa líquida) em R$ plenos'
    ),
    despesaFinanceira: nullableNumber(
      'Despesa Financeira Bruta com Juros (valor absoluto positivo) em R$ plenos'
    ),
    resultadoAntesIr: nullableNumber('Resultado Antes do IR e CSLL (LAIR) em R$ plenos'),
    lucroLiquido: nullableNumber('Lucro Líquido do Exercício em R$ plenos'),
  },
  required: [
    'receitaBruta',
    'deducoesReceita',
    'receitaLiquida',
    'custosCmv',
    'lucroBruto',
    'despesasOperacionais',
    'ebit',
    'resultadoFinanceiro',
    'despesaFinanceira',
    'resultadoAntesIr',
    'lucroLiquido',
  ],
};

const indicatorSchema: Schema = {
  type: Type.OBJECT,
  properties: {
    id: { type: Type.STRING },
    nome: { type: Type.STRING },
    categoria: {
      type: Type.STRING,
      enum: ['Liquidez', 'Estrutura', 'Rentabilidade'],
    },
    valor: nullableNumber('Valor numérico calculado do período atual (ou null se ausente)'),
    unidade: { type: Type.STRING, enum: ['x', '%', 'R$'] },
    valorAnterior: nullableNumber('Valor numérico do período anterior (ou null)'),
    status: {
      type: Type.STRING,
      enum: ['Saudável', 'Atenção', 'Crítico', 'Indisponível'],
    },
    interpretacao: { type: Type.STRING, description: 'Interpretação prática em 1 frase curta' },
    formula: { type: Type.STRING, description: 'Fórmula clássica do indicador' },
    substituicaoNumerica: {
      type: Type.STRING,
      description: 'Substituição exata com valores extraídos do balanço',
    },
    referencia: {
      type: Type.STRING,
      description: 'Parâmetro clássico de mercado / Assaf Neto',
    },
  },
  required: [
    'id',
    'nome',
    'categoria',
    'valor',
    'unidade',
    'valorAnterior',
    'status',
    'interpretacao',
    'formula',
    'substituicaoNumerica',
    'referencia',
  ],
};

export const FINANCIAL_ANALYSIS_RESPONSE_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    auditoria: {
      type: Type.OBJECT,
      properties: {
        empresa: { type: Type.STRING },
        setorEstimado: { type: Type.STRING },
        periodoAtual: { type: Type.STRING },
        periodoAnterior: { type: Type.STRING, nullable: true },
        moeda: { type: Type.STRING },
        escalaOriginal: { type: Type.STRING },
        suficienciaDados: {
          type: Type.STRING,
          enum: ['Completa', 'Parcial', 'Insuficiente'],
        },
        confirmacaoLeitura: { type: Type.STRING },
        alertasDadosAusentes: { type: Type.ARRAY, items: { type: Type.STRING } },
        informacoesAdicionaisRecomendadas: { type: Type.ARRAY, items: { type: Type.STRING } },
      },
      required: [
        'empresa',
        'setorEstimado',
        'periodoAtual',
        'periodoAnterior',
        'moeda',
        'escalaOriginal',
        'suficienciaDados',
        'confirmacaoLeitura',
        'alertasDadosAusentes',
        'informacoesAdicionaisRecomendadas',
      ],
    },
    balancoAtual: balanceSheetSchema,
    balancoAnterior: { ...balanceSheetSchema, nullable: true },
    dreAtual: dreSchema,
    dreAnterior: { ...dreSchema, nullable: true },
    analiseHorizontalVertical: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          demonstrativo: { type: Type.STRING, enum: ['Balanço', 'DRE'] },
          conta: { type: Type.STRING },
          valorAnterior: nullableNumber('Valor período anterior'),
          valorAtual: nullableNumber('Valor período atual'),
          variacaoHorizontalPct: nullableNumber('Variação horizontal %'),
          analiseVerticalAtualPct: nullableNumber('AV % período atual'),
          analiseVerticalAnteriorPct: nullableNumber('AV % período anterior'),
        },
        required: [
          'demonstrativo',
          'conta',
          'valorAnterior',
          'valorAtual',
          'variacaoHorizontalPct',
          'analiseVerticalAtualPct',
          'analiseVerticalAnteriorPct',
        ],
      },
    },
    resumoExecutivo: {
      type: Type.OBJECT,
      properties: {
        paragrafo1SaudeOperacional: { type: Type.STRING },
        paragrafo2EquilibrioFinanceiro: { type: Type.STRING },
        paragrafo3VereditoGerencial: { type: Type.STRING },
      },
      required: [
        'paragrafo1SaudeOperacional',
        'paragrafo2EquilibrioFinanceiro',
        'paragrafo3VereditoGerencial',
      ],
    },
    mapaRiscos: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          dimensao: {
            type: Type.STRING,
            enum: ['Liquidez', 'Operacional', 'Patrimonial', 'Endividamento', 'Rentabilidade'],
          },
          nivel: {
            type: Type.STRING,
            enum: ['Baixo', 'Moderado', 'Elevado', 'Crítico'],
          },
          justificativa: { type: Type.STRING },
        },
        required: ['dimensao', 'nivel', 'justificativa'],
      },
    },
    conclusaoExecutiva: {
      type: Type.OBJECT,
      properties: {
        situacaoAtual: { type: Type.STRING },
        principalProblema: { type: Type.STRING },
        principalRisco: { type: Type.STRING },
        prioridadeCorrecao: { type: Type.STRING },
      },
      required: [
        'situacaoAtual',
        'principalProblema',
        'principalRisco',
        'prioridadeCorrecao',
      ],
    },
    indicadores: {
      type: Type.OBJECT,
      properties: {
        liquidez: { type: Type.ARRAY, items: indicatorSchema },
        estruturaCapital: { type: Type.ARRAY, items: indicatorSchema },
        rentabilidade: { type: Type.ARRAY, items: indicatorSchema },
      },
      required: ['liquidez', 'estruturaCapital', 'rentabilidade'],
    },
    destaquesPositivos: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          titulo: { type: Type.STRING },
          conta: { type: Type.STRING },
          variacaoHorizontal: { type: Type.STRING },
          participacaoVertical: { type: Type.STRING },
          impactoFinanceiro: { type: Type.STRING },
          descricao: { type: Type.STRING },
        },
        required: [
          'titulo',
          'conta',
          'variacaoHorizontal',
          'participacaoVertical',
          'impactoFinanceiro',
          'descricao',
        ],
      },
    },
    pontosAtencao: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          titulo: { type: Type.STRING },
          conta: { type: Type.STRING },
          severidade: { type: Type.STRING, enum: ['Moderado', 'Elevado', 'Crítico'] },
          variacaoHorizontal: { type: Type.STRING },
          participacaoVertical: { type: Type.STRING },
          descricao: { type: Type.STRING },
          recomendacao: { type: Type.STRING },
        },
        required: [
          'titulo',
          'conta',
          'severidade',
          'variacaoHorizontal',
          'participacaoVertical',
          'descricao',
          'recomendacao',
        ],
      },
    },
  },
  required: [
    'auditoria',
    'balancoAtual',
    'balancoAnterior',
    'dreAtual',
    'dreAnterior',
    'analiseHorizontalVertical',
    'resumoExecutivo',
    'mapaRiscos',
    'conclusaoExecutiva',
    'indicadores',
    'destaquesPositivos',
    'pontosAtencao',
  ],
};

const OPENROUTER_JSON_CONTRACT_PROMPT = `Retorne EXCLUSIVAMENTE um objeto JSON válido (sem markdown, sem comentários fora do JSON) seguindo EXATAMENTE esta estrutura de chaves:
{
  "auditoria": {
    "empresa": "string",
    "setorEstimado": "string",
    "periodoAtual": "string",
    "periodoAnterior": "string | null",
    "moeda": "BRL",
    "escalaOriginal": "string",
    "suficienciaDados": "Completa | Parcial | Insuficiente",
    "confirmacaoLeitura": "string",
    "alertasDadosAusentes": ["string"],
    "informacoesAdicionaisRecomendadas": ["string"]
  },
  "balancoAtual": {
    "ativoTotal": number|null, "ativoCirculante": number|null, "disponivel": number|null,
    "clientes": number|null, "estoques": number|null, "ativoNaoCirculante": number|null,
    "imobilizado": number|null, "passivoTotal": number|null, "passivoCirculante": number|null,
    "passivoNaoCirculante": number|null, "dividaOnerosaBruta": number|null, "patrimonioLiquido": number|null
  },
  "balancoAnterior": { "...mesmas chaves ou null" } | null,
  "dreAtual": {
    "receitaBruta": number|null, "deducoesReceita": number|null, "receitaLiquida": number|null,
    "custosCmv": number|null, "lucroBruto": number|null, "despesasOperacionais": number|null,
    "ebit": number|null, "resultadoFinanceiro": number|null, "despesaFinanceira": number|null,
    "resultadoAntesIr": number|null, "lucroLiquido": number|null
  },
  "dreAnterior": { "...mesmas chaves ou null" } | null,
  "analiseHorizontalVertical": [
    {
      "demonstrativo": "Balanço | DRE",
      "conta": "string",
      "valorAnterior": number|null,
      "valorAtual": number|null,
      "variacaoHorizontalPct": number|null,
      "analiseVerticalAtualPct": number|null,
      "analiseVerticalAnteriorPct": number|null
    }
  ],
  "resumoExecutivo": {
    "paragrafo1SaudeOperacional": "string",
    "paragrafo2EquilibrioFinanceiro": "string",
    "paragrafo3VereditoGerencial": "string"
  },
  "mapaRiscos": [
    { "dimensao": "Liquidez | Operacional | Patrimonial | Endividamento | Rentabilidade", "nivel": "Baixo | Moderado | Elevado | Crítico", "justificativa": "string" }
  ],
  "conclusaoExecutiva": {
    "situacaoAtual": "string",
    "principalProblema": "string",
    "principalRisco": "string",
    "prioridadeCorrecao": "string"
  },
  "indicadores": {
    "liquidez": [{ "id": "string", "nome": "string", "categoria": "Liquidez", "valor": number|null, "unidade": "x|%|R$", "valorAnterior": number|null, "status": "Saudável|Atenção|Crítico|Indisponível", "interpretacao": "string", "formula": "string", "substituicaoNumerica": "string", "referencia": "string" }],
    "estruturaCapital": [{ "...categoria Estrutura" }],
    "rentabilidade": [{ "...categoria Rentabilidade" }]
  },
  "destaquesPositivos": [
    { "titulo": "string", "conta": "string", "variacaoHorizontal": "string", "participacaoVertical": "string", "impactoFinanceiro": "string", "descricao": "string" }
  ],
  "pontosAtencao": [
    { "titulo": "string", "conta": "string", "severidade": "Moderado | Elevado | Crítico", "variacaoHorizontal": "string", "participacaoVertical": "string", "descricao": "string", "recomendacao": "string" }
  ]
}`;

export interface AnalyzeRequestPayload {
  fileName: string;
  textContent?: string;
  pdfBase64?: string;
  primaryModel?: string;
  thinkingLevel?: 'LOW' | 'MEDIUM' | 'HIGH';
  openRouter?: {
    enabled?: boolean;
    apiKey?: string;
    model?: string;
    temperature?: number;
    simulatePrimaryFailure?: boolean;
  };
}

function stripJsonFences(raw: string): string {
  const trimmed = raw.trim();
  const fenced = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenced) return fenced[1].trim();
  const firstBrace = trimmed.indexOf('{');
  const lastBrace = trimmed.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    return trimmed.slice(firstBrace, lastBrace + 1);
  }
  return trimmed;
}

function parseAndValidateResult(rawText: string): FinancialAnalysisResult {
  const cleaned = stripJsonFences(rawText);
  let parsed: unknown;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    throw new Error('A resposta do modelo de IA não pôde ser interpretada como JSON estruturado.');
  }

  const obj = parsed as Partial<FinancialAnalysisResult>;
  if (
    !obj ||
    typeof obj !== 'object' ||
    !obj.auditoria ||
    !obj.balancoAtual ||
    !obj.dreAtual ||
    !obj.resumoExecutivo ||
    !obj.conclusaoExecutiva ||
    !obj.indicadores
  ) {
    throw new Error('A estrutura retornada pelo modelo está incompleta em relação ao padrão contábil.');
  }

  return {
    auditoria: {
      empresa: obj.auditoria.empresa || 'Empresa Analisada',
      setorEstimado: obj.auditoria.setorEstimado || 'Não informado',
      periodoAtual: obj.auditoria.periodoAtual || 'Período Atual',
      periodoAnterior: obj.auditoria.periodoAnterior ?? null,
      moeda: obj.auditoria.moeda || 'BRL',
      escalaOriginal: obj.auditoria.escalaOriginal || 'R$ (unidades plenas)',
      suficienciaDados: obj.auditoria.suficienciaDados || 'Completa',
      confirmacaoLeitura: obj.auditoria.confirmacaoLeitura || '',
      alertasDadosAusentes: Array.isArray(obj.auditoria.alertasDadosAusentes)
        ? obj.auditoria.alertasDadosAusentes
        : [],
      informacoesAdicionaisRecomendadas: Array.isArray(
        obj.auditoria.informacoesAdicionaisRecomendadas
      )
        ? obj.auditoria.informacoesAdicionaisRecomendadas
        : [],
    },
    balancoAtual: obj.balancoAtual,
    balancoAnterior: obj.balancoAnterior ?? null,
    dreAtual: obj.dreAtual,
    dreAnterior: obj.dreAnterior ?? null,
    analiseHorizontalVertical: Array.isArray(obj.analiseHorizontalVertical)
      ? obj.analiseHorizontalVertical
      : [],
    resumoExecutivo: obj.resumoExecutivo,
    mapaRiscos: Array.isArray(obj.mapaRiscos) ? obj.mapaRiscos : [],
    conclusaoExecutiva: obj.conclusaoExecutiva,
    indicadores: {
      liquidez: Array.isArray(obj.indicadores.liquidez) ? obj.indicadores.liquidez : [],
      estruturaCapital: Array.isArray(obj.indicadores.estruturaCapital)
        ? obj.indicadores.estruturaCapital
        : [],
      rentabilidade: Array.isArray(obj.indicadores.rentabilidade)
        ? obj.indicadores.rentabilidade
        : [],
    },
    destaquesPositivos: Array.isArray(obj.destaquesPositivos) ? obj.destaquesPositivos : [],
    pontosAtencao: Array.isArray(obj.pontosAtencao) ? obj.pontosAtencao : [],
  };
}

async function runGeminiPrimary(payload: AnalyzeRequestPayload): Promise<{
  analysis: FinancialAnalysisResult;
  model: string;
}> {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY não está configurada no ambiente do servidor.');
  }

  const requestedModel = payload.primaryModel || 'gemini-4-hydrogen';
  const model = ALLOWED_GEMINI_MODELS.has(requestedModel)
    ? requestedModel
    : 'gemini-4-hydrogen';

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  const userInstructionText = `Analise as demonstrações contábeis do arquivo "${payload.fileName}" seguindo rigorosamente o pipeline cognitivo de 8 passos, as normas CPC e a metodologia Assaf Neto. Retorne o diagnóstico estruturado em JSON conforme o schema.`;

  const parts: Array<
    | { text: string }
    | { inlineData: { mimeType: string; data: string } }
  > = [];

  if (payload.pdfBase64) {
    parts.push({
      inlineData: {
        mimeType: 'application/pdf',
        data: payload.pdfBase64,
      },
    });
    parts.push({ text: userInstructionText });
  } else if (payload.textContent) {
    parts.push({
      text: `${userInstructionText}\n\n=== DADOS CONTÁBEIS EXTRAÍDOS ===\n${payload.textContent}`,
    });
  } else {
    throw new Error('Nenhum conteúdo contábil ou PDF foi fornecido para análise.');
  }

  const thinkingLevel =
    payload.thinkingLevel === 'LOW'
      ? ThinkingLevel.LOW
      : payload.thinkingLevel === 'HIGH'
      ? ThinkingLevel.HIGH
      : ThinkingLevel.MEDIUM;

  const response = await ai.models.generateContent({
    model,
    contents: { parts },
    config: {
      systemInstruction: FINANCIAL_ANALYST_SYSTEM_INSTRUCTION,
      responseMimeType: 'application/json',
      responseSchema: FINANCIAL_ANALYSIS_RESPONSE_SCHEMA,
      thinkingConfig: { thinkingLevel },
    },
  });

  const text = response.text;
  if (!text) {
    throw new Error('O motor Gemini retornou uma resposta vazia.');
  }

  const analysis = parseAndValidateResult(text);
  return { analysis, model };
}

async function runOpenRouterFallback(
  payload: AnalyzeRequestPayload,
  refererUrl: string
): Promise<{
  analysis: FinancialAnalysisResult;
  model: string;
}> {
  const apiKey = (payload.openRouter?.apiKey || process.env.OPENROUTER_API_KEY || '').trim();
  if (!apiKey) {
    throw new Error('Nenhuma chave de acesso OpenRouter foi informada para o fallback.');
  }

  const model = (payload.openRouter?.model || 'anthropic/claude-3.5-sonnet').trim();
  if (!model || !/^[a-zA-Z0-9._:/-]+$/.test(model)) {
    throw new Error('Identificador de modelo OpenRouter inválido.');
  }

  const temperature =
    typeof payload.openRouter?.temperature === 'number' &&
    payload.openRouter.temperature >= 0 &&
    payload.openRouter.temperature <= 1
      ? payload.openRouter.temperature
      : 0.1;

  const userPrompt = `Analise as demonstrações contábeis do arquivo "${payload.fileName}" seguindo rigorosamente o pipeline cognitivo de 8 passos e retorne EXCLUSIVAMENTE o JSON no contrato especificado.`;

  type OpenRouterContentPart =
    | { type: 'text'; text: string }
    | { type: 'file'; file: { filename: string; file_data: string } };

  let userContent: string | OpenRouterContentPart[];
  const extraBody: Record<string, unknown> = {};

  if (payload.pdfBase64) {
    userContent = [
      { type: 'text', text: userPrompt },
      {
        type: 'file',
        file: {
          filename: payload.fileName.endsWith('.pdf') ? payload.fileName : `${payload.fileName}.pdf`,
          file_data: `data:application/pdf;base64,${payload.pdfBase64}`,
        },
      },
    ];
    extraBody.plugins = [{ id: 'file-parser', pdf: { engine: 'pdf-text' } }];
  } else if (payload.textContent) {
    userContent = `${userPrompt}\n\n=== DADOS CONTÁBEIS EXTRAÍDOS ===\n${payload.textContent}`;
  } else {
    throw new Error('Nenhum dado contábil disponível para o fallback OpenRouter.');
  }

  const response = await fetch(OPENROUTER_API_URL, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
      'HTTP-Referer': refererUrl,
      'X-Title': 'FinSight Contabil AI',
    },
    body: JSON.stringify({
      model,
      temperature,
      response_format: { type: 'json_object' },
      messages: [
        {
          role: 'system',
          content: `${FINANCIAL_ANALYST_SYSTEM_INSTRUCTION}\n\n${OPENROUTER_JSON_CONTRACT_PROMPT}`,
        },
        {
          role: 'user',
          content: userContent,
        },
      ],
      ...extraBody,
    }),
  });

  const bodyText = await response.text();
  if (!response.ok) {
    let errMsg = `HTTP ${response.status}`;
    try {
      const parsedErr = JSON.parse(bodyText);
      errMsg = parsedErr?.error?.message || parsedErr?.message || errMsg;
    } catch {
      // Keep status text
    }
    throw new Error(`OpenRouter retornou erro (${errMsg}).`);
  }

  let data: {
    choices?: Array<{ message?: { content?: string } }>;
    model?: string;
  };
  try {
    data = JSON.parse(bodyText);
  } catch {
    throw new Error('Resposta inválida recebida da API OpenRouter.');
  }

  const content = data.choices?.[0]?.message?.content;
  if (!content) {
    throw new Error('O modelo OpenRouter não retornou conteúdo textual.');
  }

  const analysis = parseAndValidateResult(content);
  return { analysis, model: data.model || model };
}

export async function analyzeFinancialStatement(
  payload: AnalyzeRequestPayload,
  refererUrl: string
): Promise<{
  analysis: FinancialAnalysisResult;
  meta: AIExecutionMeta;
}> {
  const startTime = Date.now();
  const simulateFailure = Boolean(payload.openRouter?.simulatePrimaryFailure);
  const openRouterEnabled = Boolean(payload.openRouter?.enabled);
  const hasOpenRouterKey = Boolean(
    (payload.openRouter?.apiKey || process.env.OPENROUTER_API_KEY || '').trim()
  );

  let primaryErrorMsg: string | undefined;

  try {
    if (simulateFailure) {
      throw new Error(
        'Simulação de indisponibilidade ativada pelo usuário na aba Camada de IA & Fallback.'
      );
    }

    const { analysis, model } = await runGeminiPrimary(payload);
    return {
      analysis,
      meta: {
        provider: 'gemini',
        model,
        fallbackUsed: false,
        durationMs: Date.now() - startTime,
        timestamp: new Date().toISOString(),
      },
    };
  } catch (err) {
    primaryErrorMsg = err instanceof Error ? err.message : 'Falha na execução do motor primário.';
  }

  // Automatic failover to OpenRouter when enabled and key is available
  if (openRouterEnabled && hasOpenRouterKey) {
    try {
      const { analysis, model } = await runOpenRouterFallback(payload, refererUrl);
      return {
        analysis,
        meta: {
          provider: 'openrouter',
          model,
          fallbackUsed: true,
          primaryError: primaryErrorMsg,
          durationMs: Date.now() - startTime,
          timestamp: new Date().toISOString(),
        },
      };
    } catch (fallbackErr) {
      const fallbackMsg =
        fallbackErr instanceof Error ? fallbackErr.message : 'Erro desconhecido no OpenRouter.';
      throw new Error(
        `Motor primário (Gemini) falhou: ${primaryErrorMsg} | Fallback OpenRouter também falhou: ${fallbackMsg}`
      );
    }
  }

  throw new Error(
    openRouterEnabled && !hasOpenRouterKey
      ? `Motor primário falhou (${primaryErrorMsg}) e o Fallback OpenRouter está ativo, porém sem chave de acesso configurada.`
      : `Erro na análise com IA primária: ${primaryErrorMsg}`
  );
}

export async function testOpenRouterConnection(params: {
  apiKey?: string;
  model: string;
  refererUrl: string;
}): Promise<{ ok: boolean; model: string; latencyMs: number; reply: string }> {
  const apiKey = (params.apiKey || process.env.OPENROUTER_API_KEY || '').trim();
  if (!apiKey) {
    throw new Error('Informe uma chave de acesso OpenRouter para realizar o teste.');
  }

  const model = (params.model || '').trim();
  if (!model || !/^[a-zA-Z0-9._:/-]+$/.test(model)) {
    throw new Error('Informe um ID de modelo OpenRouter válido (ex: anthropic/claude-3.5-sonnet).');
  }

  const start = Date.now();
  const response = await fetch(OPENROUTER_API_URL, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
      'HTTP-Referer': params.refererUrl,
      'X-Title': 'FinSight Contabil AI',
    },
    body: JSON.stringify({
      model,
      max_tokens: 32,
      temperature: 0,
      messages: [
        {
          role: 'user',
          content: 'Responda apenas com: Conexão FinSight OK.',
        },
      ],
    }),
  });

  const text = await response.text();
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const parsed = JSON.parse(text);
      message = parsed?.error?.message || parsed?.message || message;
    } catch {
      // ignore
    }
    throw new Error(`Falha ao validar no OpenRouter: ${message}`);
  }

  const parsed = JSON.parse(text) as {
    choices?: Array<{ message?: { content?: string } }>;
    model?: string;
  };

  return {
    ok: true,
    model: parsed.model || model,
    latencyMs: Date.now() - start,
    reply: (parsed.choices?.[0]?.message?.content || 'Conexão validada.').trim(),
  };
}
