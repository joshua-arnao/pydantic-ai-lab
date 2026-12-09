import os
from dotenv import load_dotenv
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider
from decimal import Decimal

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


class Transaction(BaseModel):
    """Pago confirmado: dinero que salió de la cuenta del usuario."""
    merchant: str = Field(
        description='Comercio o beneficiario del pago')
    amount: Decimal | None = Field(gt=0,
                                   description='Monto pagado, con sus decimales')
    currency: Literal["PEN", "USD"] = Field(
        description='tipo de moneda utilizada en la transacción')
    bank: str | None = Field(
        default=None, description='Banco o Billetera digital mencionado en el correo; None si no aparece. Yape es una billetera digital')


class NoTransaction(BaseModel):
    """El correo no confirma un pago realizado por el usuario."""
    reason: str = Field(
        description="Motivo breve por el que no es un pago")


INSTRUCTIONS = """
Analiza un solo correo y clasifícalo.

Es Transaction solo si el correo confirma que salió dinero del usuario
(compra, consumo, yapeo o transferencia enviada) en PEN o USD.

Es NoTransaction en cualquier otro caso, por ejemplo:
- abonos o dinero recibido
- promociones
- avisos de envío o entrega que no confirman el cobro
- pagos en otra moneda

No inventes datos que no estén en el correo.
"""


model = OpenAIResponsesModel(
    'gpt-6-luna', provider=OpenAIProvider(api_key=OPENAI_API_KEY))

agent = Agent(model, output_type=[Transaction, NoTransaction],
              instructions=INSTRUCTIONS)

# result_sync_1 = agent.run_sync("""
# Te comparto mi correo:
# por hoy 2x1 en medias corre que se acaban
# """)

# output = result_sync_1.output


emails = [
    "Monto de yapeo: S/ 12.70\nNombre del Beneficiario: FRUTERIA DEMO\nNº de operación: 0000001",
    "Recibiste un abono por transferencia en tu cuenta ****0000.\nMonto: S/ 1,500.00",
    "Tu pedido #00000 por USD 15.00 ya salió. Llegará en 25 minutos.",
    "Realizaste un consumo de USD 9.99 con tu tarjeta ****0000 en STREAMING DEMO.",
]

totals: dict[str, Decimal] = {}

emails_without_payment: int = 0

for number, email in enumerate(emails, start=1):
    output = agent.run_sync(email).output

    if isinstance(output, Transaction):
        current_total = totals.get(output.currency, Decimal("0.00"))
        totals[output.currency] = current_total + output.amount
        print(f"{number}. Pago: {output.currency} {output.amount} - {output.merchant}")
    else:
        print(f"{number}. Sin pago: {output.reason}")
        emails_without_payment += 1

print(f"Totales: {totals}")
print(f"correos sin pago: {emails_without_payment}")

# result_sync_2 = type(result_sync_1.output)
# print(result_sync_2)

# result_sync_3 = type(result_sync_1.output.amount)
# print(result_sync_3)

# question_result = agent.run_sync("Cuantos correos puedes leer?")
# print(question_result.output)
