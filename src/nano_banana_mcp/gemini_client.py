"""Google Gemini API client for Nano Banana Pro image generation."""

import os
import logging
import base64
from typing import Optional
from google import genai

logger = logging.getLogger(__name__)


class GeminiImageClient:
    """Client for Google's Nano Banana Pro (Gemini 3 Pro Image) model."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Gemini client.

        Args:
            api_key: Google API key. If not provided, will use GOOGLE_API_KEY env var.
        """
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Google API key not found. Please set GOOGLE_API_KEY environment variable "
                "or pass api_key parameter."
            )

        self.client = genai.Client(api_key=self.api_key)
        logger.info("Gemini client initialized successfully")

    async def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        model: str = "gemini-2.5-flash-image"
    ) -> dict:
        """Generate an image using Gemini's image generation models.

        Args:
            prompt: The text description of the image to generate
            width: Image width in pixels (default: 1024)
            height: Image height in pixels (default: 1024)
            model: Model to use (default: gemini-2.5-flash-image)

        Returns:
            dict with 'image_data' (base64), 'mime_type', 'width', 'height'

        Raises:
            Exception: If image generation fails
        """
        try:
            logger.info(f"Generating image with prompt: '{prompt[:50]}...' ({width}x{height})")

            # Map dimensions to supported aspect ratios
            # Supported: '1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9'
            ratio = width / height

            # Find closest supported aspect ratio
            if ratio >= 2.2:
                aspect_ratio = "21:9"
            elif ratio >= 1.7:
                aspect_ratio = "16:9"
            elif ratio >= 1.4:
                aspect_ratio = "3:2"
            elif ratio >= 1.15:
                aspect_ratio = "4:3"
            elif ratio >= 1.05:
                aspect_ratio = "5:4"
            elif ratio >= 0.95:
                aspect_ratio = "1:1"
            elif ratio >= 0.85:
                aspect_ratio = "4:5"
            elif ratio >= 0.7:
                aspect_ratio = "3:4"
            elif ratio >= 0.5:
                aspect_ratio = "9:16"
            else:
                aspect_ratio = "2:3"

            # Determine image size based on dimensions
            # Gemini 3 Pro supports 1K, 2K, 4K; Flash only supports 1K
            if max(width, height) > 2048:
                image_size = "4K"
            elif max(width, height) > 1024:
                image_size = "2K"
            else:
                image_size = "1K"

            # Generate image using generateContent with IMAGE modality
            response = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=genai.types.ImageConfig(
                        aspect_ratio=aspect_ratio,
                        image_size=image_size if model == "gemini-3-pro-image-preview" else None
                    )
                )
            )

            # Extract the generated image from response
            if not response.candidates:
                raise Exception("No image candidates were generated")

            candidate = response.candidates[0]
            if not candidate.content or not candidate.content.parts:
                raise Exception("No content parts in response")

            # Get the image data from the first part
            part = candidate.content.parts[0]
            if not hasattr(part, 'inline_data'):
                raise Exception("No inline_data in response part")

            # Convert image bytes to base64
            image_bytes = part.inline_data.data
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')

            result = {
                "image_data": image_base64,
                "mime_type": part.inline_data.mime_type,
                "width": width,
                "height": height,
                "prompt": prompt
            }

            logger.info("Image generated successfully")
            return result

        except Exception as e:
            logger.error(f"Failed to generate image: {str(e)}")
            raise Exception(f"Image generation failed: {str(e)}")
