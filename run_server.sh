#!/bin/bash
# Wrapper script to run the Nano Banana Pro MCP server

# Set up environment
export PYTHONPATH="/workspaces/website/nano-banana-mcp-server/src:$PYTHONPATH"
export PATH="/workspaces/website/nano-banana-mcp-server/.venv/bin:$PATH"

# Ensure GOOGLE_API_KEY is set
if [ -z "$GOOGLE_API_KEY" ]; then
    echo "Error: GOOGLE_API_KEY environment variable is not set" >&2
    exit 1
fi

# Run the server using the venv Python
exec /workspaces/website/nano-banana-mcp-server/.venv/bin/python \
    -c "
import sys
sys.path.insert(0, '/workspaces/website/nano-banana-mcp-server/src')

# Try to import and run without asyncio first to test
try:
    from nano_banana_mcp import server
    # If this works, run main
    import asyncio
    asyncio.run(server.main())
except ImportError as e:
    print(f'Import error: {e}', file=sys.stderr)
    sys.exit(1)
"
