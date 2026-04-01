from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


TICKET_ROWS = [
    (
        "billing",
        [
            "Minha fatura veio em duplicidade e preciso revisar o valor",
            "Fui cobrado duas vezes pelo mesmo servico contratado",
            "O boleto foi emitido com um valor acima do combinado",
            "O desconto comercial nao apareceu na cobranca final",
            "Preciso contestar uma taxa extra incluida nesta fatura",
            "Nao consigo entender a composicao do valor cobrado neste mes",
        ],
        "billing_ops",
    ),
    (
        "technical",
        [
            "O sistema apresenta erro ao carregar o painel principal",
            "Nao consigo concluir a operacao por falha tecnica recorrente",
            "A aplicacao esta muito lenta e trava ao consultar dados",
            "Recebo uma mensagem de erro ao salvar o formulario",
            "O servico ficou indisponivel durante a madrugada",
            "Depois da atualizacao a plataforma passou a falhar com frequencia",
        ],
        "technical_support",
    ),
    (
        "access",
        [
            "Nao consigo redefinir minha senha corporativa",
            "Meu acesso foi bloqueado apos varias tentativas de login",
            "Preciso liberar o perfil de um novo colaborador no sistema",
            "A autenticacao multifator nao esta funcionando no celular",
            "Nao recebi o codigo para entrar na plataforma",
            "O usuario foi criado mas continua sem permissao de acesso",
        ],
        "identity_support",
    ),
    (
        "delivery",
        [
            "Meu pedido ainda nao foi entregue no prazo informado",
            "A entrega chegou com atraso e sem atualizacao no rastreio",
            "Preciso saber onde esta a encomenda enviada ontem",
            "O rastreamento nao mudou desde a coleta do produto",
            "A transportadora informou uma data diferente da combinada",
            "O pedido saiu para entrega mas nao foi recebido no endereco",
        ],
        "logistics",
    ),
]

CHANNELS = [
    "abri o chamado pelo portal",
    "informei isso por email ao time",
    "o cliente relatou isso no chat",
    "o caso chegou pela central de atendimento",
    "o registro foi criado pelo analista da operacao",
]

URGENCY = [
    "com impacto alto na rotina",
    "com prioridade moderada",
    "e preciso de retorno ainda hoje",
    "sem alternativa operacional no momento",
]

CONTEXTS = [
    "isso acontece desde ontem e ja tentei repetir o procedimento",
    "o problema continua mesmo apos nova tentativa de validacao",
    "o comportamento mudou depois de uma atualizacao recente",
    "esse ponto afeta o atendimento do cliente final",
]


def build_ticket_dataset() -> pd.DataFrame:
    rows: list[dict[str, str | int]] = []
    ticket_id = 1000
    for category, templates, team in TICKET_ROWS:
        for idx, template in enumerate(templates):
            for channel in CHANNELS:
                for urgency in URGENCY:
                    context = CONTEXTS[(idx + len(channel)) % len(CONTEXTS)]
                    rows.append(
                        {
                            "ticket_id": f"TCK-{ticket_id}",
                            "text": f"{template}. {channel}. {urgency}. {context}.",
                            "category": category,
                            "scenario_family": f"{category}_scenario_{idx}",
                            "recommended_team": team,
                            "priority_hint": "high" if "hoje" in urgency or idx in (0, 1) else "medium",
                        }
                    )
                    ticket_id += 1
    return pd.DataFrame(rows)


def ensure_raw_dataset(base_dir: str | Path) -> Path:
    base_path = Path(base_dir)
    raw_dir = base_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "tickets.csv"
    dataframe = build_ticket_dataset()
    with NamedTemporaryFile("w", suffix=".csv", delete=False, dir=raw_dir, encoding="utf-8") as tmp_file:
        temp_path = Path(tmp_file.name)
    try:
        dataframe.to_csv(temp_path, index=False)
        temp_path.replace(csv_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return csv_path
