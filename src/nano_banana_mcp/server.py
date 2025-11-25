#!/usr/bin/env python3
"""MCP server for Nano Banana Pro (Gemini 3 Pro Image) image generation."""

import asyncio
import base64
import logging
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool,
    TextContent,
    ImageContent,
    EmbeddedResource,
)

from .gemini_client import GeminiImageClient

# Setup logging to stderr (not stdout!)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger(__name__)

# Initialize MCP server
app = Server("nano-banana-pro")

# Global Gemini client (will be initialized on first use)
gemini_client: GeminiImageClient | None = None


def get_gemini_client() -> GeminiImageClient:
    """Get or create the Gemini client instance."""
    global gemini_client
    if gemini_client is None:
        gemini_client = GeminiImageClient()
    return gemini_client


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return [
        Tool(
            name="generate_image",
            description="Generate an image using Google's Nano Banana Pro (Gemini 3 Pro Image) model. "
                       "Nano Banana Pro excels at creating high-quality images with correctly rendered text, "
                       "supporting multiple languages and offering professional controls over camera angles, "
                       "lighting, depth of field, and color grading.",
            inputSchema={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed description of the image to generate. "
                                     "Be specific about composition, style, lighting, colors, and any text to include."
                    },
                    "width": {
                        "type": "integer",
                        "description": "Image width in pixels (default: 1024). Nano Banana Pro supports up to 4K resolution.",
                        "default": 1024,
                        "minimum": 256,
                        "maximum": 4096
                    },
                    "height": {
                        "type": "integer",
                        "description": "Image height in pixels (default: 1024). Nano Banana Pro supports up to 4K resolution.",
                        "default": 1024,
                        "minimum": 256,
                        "maximum": 4096
                    },
                    "model": {
                        "type": "string",
                        "description": "Gemini model to use for image generation",
                        "default": "gemini-2.5-flash-image",
                        "enum": ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"]
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Optional file path to save the generated image. If provided, the image will be saved to this location. Supports .png, .jpg, .jpeg, .webp extensions."
                    }
                },
                "required": ["prompt"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent | ImageContent | EmbeddedResource]:
    """Handle tool calls."""
    if name != "generate_image":
        raise ValueError(f"Unknown tool: {name}")

    try:
        # Extract parameters
        prompt = arguments.get("prompt")
        if not prompt:
            raise ValueError("prompt is required")

        width = arguments.get("width", 1024)
        height = arguments.get("height", 1024)
        model = arguments.get("model", "gemini-2.5-flash-image")
        file_path = arguments.get("file_path")

        # Validate dimensions
        if not (256 <= width <= 4096):
            raise ValueError(f"width must be between 256 and 4096, got {width}")
        if not (256 <= height <= 4096):
            raise ValueError(f"height must be between 256 and 4096, got {height}")

        logger.info(f"Generating image: '{prompt[:50]}...' at {width}x{height}")

        # Generate image
        client = get_gemini_client()
        result = await client.generate_image(
            prompt=prompt,
            width=width,
            height=height,
            model=model
        )

        # Save image to file if path is provided
        saved_path = None
        if file_path:
            try:
                # Ensure parent directory exists
                path = Path(file_path)
                path.parent.mkdir(parents=True, exist_ok=True)

                # Decode base64 and save
                image_bytes = base64.b64decode(result["image_data"])
                path.write_bytes(image_bytes)
                saved_path = str(path.resolve())
                logger.info(f"Image saved to: {saved_path}")
            except Exception as e:
                logger.error(f"Failed to save image to {file_path}: {e}")
                raise ValueError(f"Failed to save image: {str(e)}")

        # Build response text
        response_text = f"Generated image for prompt: '{prompt}'\nDimensions: {width}x{height}"
        if saved_path:
            response_text += f"\nSaved to: {saved_path}"
        response_text += f"\n\nBase64 data (first 100 chars): {result['image_data'][:100]}..."
        response_text += f"\nFull length: {len(result['image_data'])} characters"

        # Return the generated image
        return [
            TextContent(
                type="text",
                text=response_text
            ),
            ImageContent(
                type="image",
                data=result["image_data"],
                mimeType=result["mime_type"]
            )
        ]

    except Exception as e:
        logger.error(f"Error generating image: {str(e)}", exc_info=True)
        return [
            TextContent(
                type="text",
                text=f"Error generating image: {str(e)}"
            )
        ]


async def main():
    """Run the MCP server."""
    logger.info("Starting Nano Banana Pro MCP server...")

    try:
        # Initialize client to validate API key early
        get_gemini_client()
        logger.info("Gemini client initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Gemini client: {e}")
        logger.error("Please ensure GOOGLE_API_KEY environment variable is set")
        sys.exit(1)

    # Run the server
    async with stdio_server() as (read_stream, write_stream):
        logger.info("Server running on stdio")
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
