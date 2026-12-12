import os
from dotenv import load_dotenv
from typing import Literal
from decimal import Decimal

from dataclasses import dataclass
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

load_dotenv()

emails = [
    {
        "id": "19b0000000000001",
        "thread_id": "19b0000000000001",
        "sender": "Yape Demo <notificaciones@yape-demo.example>",
        "to": "usuario@demo.example",
        "subject": "Constancia de yapeo",
        "date": "2026-12-01T09:15:00-05:00",
        "labels": ["INBOX", "CATEGORY_UPDATES"],
        "body": "Monto de yapeo: S/ 12.70\nNombre del Beneficiario: FRUTERIA DEMO\nNº de operación: 0000001"
    },
    {
        "id": "19b0000000000002",
        "thread_id": "19b0000000000002",
        "sender": "Banco Demo <alertas@banco-demo.example>",
        "to": "usuario@demo.example",
        "subject": "Recibiste un abono",
        "date": "2026-12-02T14:40:00-05:00",
        "labels": ["INBOX", "CATEGORY_UPDATES"],
        "body": "Recibiste un abono por transferencia en tu cuenta ****0000.\nMonto: S/ 1,500.00"
    },
    {
        "id": "19b0000000000003",
        "thread_id": "19b0000000000003",
        "sender": "Delivery Demo <pedidos@delivery-demo.example>",
        "to": "usuario@demo.example",
        "subject": "Tu pedido salió",
        "date": "2026-12-03T20:05:00-05:00",
        "labels": ["INBOX", "CATEGORY_PROMOTIONS"],
        "body": "Tu pedido #00000 por USD 15.00 ya salió. Llegará en 25 minutos."
    },
    {
        "id": "19b0000000000004",
        "thread_id": "19b0000000000004",
        "sender": "Banco Demo <alertas@banco-demo.example>",
        "to": "usuario@demo.example",
        "subject": "Consumo con tarjeta",
        "date": "2026-12-04T11:22:00-05:00",
        "labels": ["INBOX", "CATEGORY_UPDATES"],
        "body": "Realizaste un consumo de USD 9.99 con tu tarjeta ****0000 en STREAMING DEMO."
    }
]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

INSTRUCTIONS = """
Obtén los correos usando la herramienta disponible y clasifica cada uno individualmente.

Para cada correo:
Es Transaction solo si el correo confirma que salió dinero del usuario
(compra, consumo, yapeo o transferencia enviada) en PEN o USD.

Es NoTransaction en cualquier otro caso, por ejemplo:
- abonos o dinero recibido
- promociones
- avisos de envío o entrega que no confirman el cobro
- pagos en otra moneda

No inventes datos que no estén en los correos.
"""


@dataclass
class EmailDeps:
    emails: list[dict]


deps = EmailDeps(emails=emails)


class Transaction(BaseModel):
    """Pago confirmado: dinero que salió de la cuenta del usuario."""
    merchant: str = Field(
        description='Comercio o beneficiario del pago')
    amount: Decimal = Field(gt=0,
                            description='Monto pagado, con sus decimales')
    currency: Literal["PEN", "USD"] = Field(
        description='tipo de moneda utilizada en la transacción')
    bank: str | None = Field(
        default=None, description='Banco o Billetera digital mencionado en el correo; None si no aparece. Yape es una billetera digital')


class NoTransaction(BaseModel):
    """El correo no confirma un pago realizado por el usuario."""
    reason: str = Field(
        description="Motivo breve por el que no es un pago")


model = OpenAIResponsesModel(
    'gpt-6-luna', provider=OpenAIProvider(api_key=OPENAI_API_KEY))
agent = Agent(model, output_type=list[Transaction | NoTransaction], deps_type=EmailDeps,
              instructions=INSTRUCTIONS)


@agent.tool
def get_emails(ctx: RunContext[EmailDeps], limit: int) -> list[dict]:
    """Obtiene una lista de correos recientes para analizar.

    Args:
        limit: Cantidad máxima de correos a devolver.
    """
    return ctx.deps.emails[:limit]


response = agent.run_sync(
    "Revisa los últimos 4 correos y clasifícalos para identificar los consumos realizados.", deps=deps)

result_output = response.output

totals: dict[str, Decimal] = {}
emails_without_payment: int = 0

for number, email in enumerate(result_output, start=1):
    if isinstance(email, Transaction):
        current_total = totals.get(email.currency, Decimal("0.00"))
        totals[email.currency] = current_total + email.amount
        print(f"{number}. Pago: {email.currency} {email.amount} - {email.merchant}")
    else:
        print(f"{number}. Sin pago: {email}")
        emails_without_payment += 1

print(f"Totales: {totals}")
print(f"correos sin pago: {emails_without_payment}")
print(response.all_messages())
