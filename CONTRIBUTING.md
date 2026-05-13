# Contributing to Agentic RAG Platform

Thank you for your interest in contributing to the Agentic RAG Platform!

## Development Setup

### Prerequisites
- Python 3.12+
- uv package manager
- Docker & Docker Compose
- Git

### Setup Steps

1. **Fork and Clone**
   ```bash
   git clone https://github.com/your-username/agentic-rag.git
   cd agentic-rag
   ```

2. **Install Dependencies**
   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install -e ".[dev,test,docs]"
   ```

3. **Start Services**
   ```bash
   docker-compose up -d
   ```

4. **Run Tests**
   ```bash
   make test
   ```

## Development Workflow

### 1. Create a Branch
```bash
git checkout -b feature/your-feature-name
```

### 2. Make Changes
- Write code following our style guide
- Add tests for new functionality
- Update documentation

### 3. Run Checks
```bash
make check  # Runs lint, format, typecheck
make test   # Runs all tests
```

### 4. Commit Changes
```bash
git add .
git commit -m "feat: add new feature"
```

Follow [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `test:` Test changes
- `refactor:` Code refactoring
- `chore:` Maintenance tasks

### 5. Push and Create PR
```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub.

## Code Style

### Python Style
- Follow PEP 8
- Use type hints everywhere
- Maximum line length: 100 characters
- Use Black for formatting
- Use Ruff for linting

### Documentation
- Docstrings for all public APIs
- Google-style docstrings
- Include examples where helpful

### Testing
- Write tests for all new code
- Aim for >80% code coverage
- Use pytest fixtures
- Mock external dependencies

## Project Structure

```
packages/
├── core/           # Core abstractions
├── orchestration/  # Orchestration logic
├── agents/         # Agent implementations
├── ingestion/      # Ingestion pipeline
├── retrieval/      # Retrieval pipeline
├── generation/     # Generation pipeline
├── infrastructure/ # Infrastructure code
└── plugins/        # Plugin system
```

## Adding New Features

### Adding a New Strategy

1. **Create Strategy Class**
   ```python
   from packages.core.strategies.base import Strategy
   
   class MyStrategy(Strategy[InputT, OutputT]):
       async def execute(self, input_data, context):
           # Implementation
           pass
   ```

2. **Register Strategy**
   ```python
   registry.register_strategy("type", "name", MyStrategy)
   ```

3. **Add Tests**
   ```python
   @pytest.mark.asyncio
   async def test_my_strategy():
       strategy = MyStrategy(config={})
       result = await strategy.execute(input_data, context)
       assert result is not None
   ```

### Adding a New Agent

1. **Extend BaseAgent**
   ```python
   from packages.core.agents.base import BaseAgent
   
   class MyAgent(BaseAgent):
       async def _execute_internal(self, input_data, context, tool):
           # Implementation
           pass
   ```

2. **Define Capabilities**
   ```python
   capabilities = [
       AgentCapability(
           name="my_capability",
           supported_tasks=["task1", "task2"]
       )
   ]
   ```

3. **Register with DI Container**
   ```python
   @provider
   def provide_my_agent(self, ...):
       return MyAgent(...)
   ```

## Testing Guidelines

### Unit Tests
- Test single components
- Mock all dependencies
- Fast execution (<1s per test)

### Integration Tests
- Test component interactions
- Use test containers when needed
- Moderate execution time

### End-to-End Tests
- Test complete workflows
- Use real services
- Slower execution acceptable

## Documentation

### Code Documentation
- Docstrings for all public APIs
- Type hints for all parameters
- Examples in docstrings

### User Documentation
- Update README.md
- Add guides in docs/
- Update API documentation

## Review Process

### PR Requirements
- All tests passing
- Code coverage maintained
- Documentation updated
- No linting errors
- Approved by maintainer

### Review Checklist
- [ ] Code follows style guide
- [ ] Tests are comprehensive
- [ ] Documentation is clear
- [ ] No breaking changes (or documented)
- [ ] Performance impact considered

## Getting Help

- **Issues**: GitHub Issues for bugs and features
- **Discussions**: GitHub Discussions for questions
- **Discord**: [Link to Discord] for real-time chat

## License

By contributing, you agree that your contributions will be licensed under the project's license.
