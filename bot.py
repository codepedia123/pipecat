import os
import sys
import logging
from pathlib import Path
from typing import Any

# Optional .env for local dev
if Path(".env").exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=".env", override=True)
    except Exception:
        print("python-dotenv not installed or failed; .env not loaded.")

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bot")

# Pipecat core imports
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.runner.types import RunnerArguments

from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.services.daily import DailyParams

# Services
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

# VAD
from pipecat.audio.vad.silero import SileroVADAnalyzer

# Optional flows (if installed)
try:
    from pipecat_flows import FlowManager, FlowArgs
except Exception as e:
    logger.warning(f"Flows disabled (pipecat_flows not installed): {e}")
    FlowManager = None
    class FlowArgs(dict): pass

# -------------------------
nodes = {
    "greeting": {
        "role_messages": [{"role": "system", "content": "You are Emma from Star Cleaning and More — warm, upbeat, helpful."}],
        "task_messages": [{"role": "system", "content": "Hi! This is Emma from Star Cleaning and More, thanks for contacting us. Whom am I talking with today?"}]
    },
    "service_type": {
        "task_messages": [{"role": "system", "content": "What type of cleaning service are you looking for today? (residential/commercial)"}]
    },
    "done": {
        "task_messages": [{"role": "system", "content": "Thanks — we'll get started on that."}]
    }
}
flow_config = {"initial_node": "greeting", "nodes": nodes}
# -------------------------

async def run_bot(transport: BaseTransport, runner_args: Any):
    logger.info("run_bot: starting runtime")
    required = ["DEEPGRAM_API_KEY", "OPENAI_API_KEY", "ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID"]
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        raise RuntimeError(f"Missing required env vars: {', '.join(missing)}")

    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))
    tts = ElevenLabsTTSService(api_key=os.getenv("ELEVENLABS_API_KEY"),
                               voice_id=os.getenv("ELEVENLABS_VOICE_ID"))
    llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))

    initial_messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]
    ctx = OpenAILLMContext(initial_messages)
    ctx_agg = llm.create_context_aggregator(ctx)

    pipe = Pipeline([
        transport.input(),
        stt,
        ctx_agg.user(),
        llm,
        tts,
        transport.output(),
        ctx_agg.assistant(),
    ])

    task = PipelineTask(pipe, params=PipelineParams(
        allow_interruptions=True,
        enable_metrics=True,
        enable_usage_metrics=True,
        report_only_initial_ttfb=True
    ))

    # flows (optional)
    flow_mgr = None
    if FlowManager:
        flow_mgr = FlowManager(task=task, llm=llm, context_aggregator=ctx_agg, flow_config=flow_config)
        await flow_mgr.initialize()

    @transport.event_handler("on_client_connected")
    async def _on_client_connected(transport_obj, client):
        logger.info("Client connected")

    @transport.event_handler("on_client_disconnected")
    async def _on_client_disconnected(transport_obj, client):
        logger.info("Client disconnected -> cancelling task")
        await task.cancel()

    handle_sigint = getattr(runner_args, "handle_sigint", True)
    runner = PipelineRunner(handle_sigint=handle_sigint)
    await runner.run(task)

# Entrypoint for Pipecat Cloud (Daily/WebRTC/Telephony/WebSocket)
async def bot(runner_args):
    """
    Handles all entrypoint types for Pipecat Cloud, including:
    - RunnerArguments (Daily/WebRTC/Telephony)
    - WebSocketSessionArguments (Cloud WebSocket sessions, classic)
    - PipecatSessionArguments (Cloud WebSocket sessions, new)
    """
    # Import here to avoid import error when running without websocket support
    try:
        from pipecat.runner.types import WebSocketSessionArguments
    except ImportError:
        WebSocketSessionArguments = None
    try:
        from pipecatcloud.agent import PipecatSessionArguments
    except ImportError:
        PipecatSessionArguments = None

    is_ws = False
    ws = None

    if WebSocketSessionArguments and isinstance(runner_args, WebSocketSessionArguments):
        is_ws = True
        ws = runner_args.websocket
    elif PipecatSessionArguments and isinstance(runner_args, PipecatSessionArguments):
        is_ws = True
        ws = runner_args.websocket

    if is_ws and ws is not None:
        logger.info("Pipecat Cloud WebSocket session started")
        logger.info(f"Session ID: {getattr(runner_args, 'session_id', None)}")
        logger.info(f"Custom data: {getattr(runner_args, 'body', None)}")
        # Wrap websocket into Pipecat transport
        from pipecat.transports.network.fastapi_websocket import FastAPIWebsocketTransport, FastAPIWebsocketParams
        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            add_wav_header=True,
            audio_in_user_tracks=False,
        )
        transport = FastAPIWebsocketTransport(websocket=ws, params=params)
        class DummyRunnerArgs:
            handle_sigint = False
        dummy_runner_args = DummyRunnerArgs()
        await run_bot(transport, dummy_runner_args)
        return

    # Normal (Daily/WebRTC/Telephony) entrypoint
    logger.info("bot(...) called by runner; creating transport...")

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            audio_in_user_tracks=False,
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            audio_in_user_tracks=False,
        ),
    }

    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)

# Optional FastAPI WebSocket server for **local** custom frontends (not used on Cloud)
def make_ws_app():
    try:
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        import uvicorn
        from pipecat.transports.network.fastapi_websocket import FastAPIWebsocketTransport, FastAPIWebsocketParams
    except Exception as exc:
        raise RuntimeError("FastAPI and pipecat FastAPI websocket transport must be installed to use --serve-ws") from exc

    app = FastAPI()

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()

        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            add_wav_header=True,
            audio_in_user_tracks=False,
        )

        transport = FastAPIWebsocketTransport(websocket=websocket, params=params)

        class DummyRunnerArgs:
            handle_sigint = False
        dummy_runner_args = DummyRunnerArgs()

        try:
            await run_bot(transport, dummy_runner_args)
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected by client")
        except Exception as e:
            logger.exception(f"Exception while running bot for WebSocket client: {e}")
        finally:
            try:
                await transport.close()
            except Exception:
                pass

    return app

if __name__ == "__main__":
    if "--serve-ws" in sys.argv:
        app = make_ws_app()
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        from pipecat.runner.run import main
        main()
