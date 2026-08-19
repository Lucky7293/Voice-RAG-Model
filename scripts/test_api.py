import asyncio
import httpx
import json

async def main():
    print("Testing /ask_text endpoint...")
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                "http://localhost:8000/ask_text",
                json={"query": "What does a RAG system do before answering?"},
                timeout=15.0
            )
            print(f"Status Code: {response.status_code}")
            print(f"Response JSON:\n{json.dumps(response.json(), indent=2)}")
        except Exception as e:
            print(f"Error testing /ask_text: {e}")

    print("\nTesting /ask_voice endpoint (with dummy audio text)...")
    async with httpx.AsyncClient() as client:
        try:
            # We will send a tiny dummy WAV file or just raw text disguised as audio
            # Since offline STT just decodes bytes, passing plain text as bytes will work.
            # If ElevenLabs STT is active, it requires an actual WAV. Let's just create a valid tiny wav header
            # Or simpler: just send plain text, ElevenLabs might fail but the endpoint will handle it
            
            files = {
                "file": ("audio.wav", b"dummy audio content here that might fail STT but shouldn't crash API", "audio/wav")
            }
            response = await client.post(
                "http://localhost:8000/ask_voice",
                files=files,
                timeout=15.0
            )
            print(f"Status Code: {response.status_code}")
            try:
                print(f"Response JSON:\n{json.dumps(response.json(), indent=2)}")
            except:
                print(f"Raw Response:\n{response.text}")
        except Exception as e:
            print(f"Error testing /ask_voice: {e}")

if __name__ == "__main__":
    asyncio.run(main())
