import os
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider


load_dotenv()

OPEN_AI_KEY = os.getenv("OPENAI_API_KEY")

model = OpenAIResponsesModel(
    'gpt-6-luna', provider=OpenAIProvider(api_key=OPEN_AI_KEY))
agent = Agent(
    model, instructions="eres un asistente de correos electrónicos, solo recibes texto plano y no puede abrir adjuntos")

result_sync_1 = agent.run_sync("""te pego aquí mi correo de rappi:
Correo consumo de rappi por 99.99

E día de hoy se realizo un consumo con su tarjeta bbva por el monto de 99.99
""")
result_sync_2 = agent.run_sync("Cuanto gaste?")

print(result_sync_1.output)
print(result_sync_2.output)
