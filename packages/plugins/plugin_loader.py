"""Plugin loader for dynamic plugin discovery and loading."""

import importlib.util
import structlog
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

logger = structlog.get_logger(__name__)


@dataclass
class PluginManifest:
    """
    Plugin manifest describing plugin metadata.
    
    Attributes:
        name: Plugin name
        version: Plugin version
        description: Plugin description
        entry_point: Entry point module path
        dependencies: Plugin dependencies
        capabilities: Plugin capabilities
        metadata: Additional metadata
    """

    name: str
    version: str
    description: str
    entry_point: str
    dependencies: List[str]
    capabilities: List[str]
    metadata: Dict[str, Any]


class Plugin(Protocol):
    """
    Protocol defining the plugin interface.
    
    All plugins must implement this interface.
    """

    name: str
    version: str

    def initialize(self, config: Dict[str, Any]) -> None:
        """
        Initialize the plugin.
        
        Args:
            config: Plugin configuration
        """
        ...

    def register(self, registry: Any) -> None:
        """
        Register plugin components with the system.
        
        Args:
            registry: Component registry
        """
        ...

    def shutdown(self) -> None:
        """Shutdown the plugin."""
        ...


class PluginLoader:
    """
    Plugin loader for discovering and loading plugins.
    
    Supports:
    - Auto-discovery from plugin directory
    - Manifest-based plugin loading
    - Dependency resolution
    - Plugin lifecycle management
    """

    def __init__(self, plugin_directory: str) -> None:
        """
        Initialize plugin loader.
        
        Args:
            plugin_directory: Directory containing plugins
        """
        self.plugin_directory = Path(plugin_directory)
        self.loaded_plugins: Dict[str, Plugin] = {}
        self.logger = logger.bind(component="plugin_loader")

    def discover_plugins(self) -> List[PluginManifest]:
        """
        Discover plugins in the plugin directory.
        
        Returns:
            List of discovered plugin manifests
        """
        self.logger.info("discovering_plugins", directory=str(self.plugin_directory))
        
        manifests: List[PluginManifest] = []
        
        if not self.plugin_directory.exists():
            self.logger.warning("plugin_directory_not_found")
            return manifests
        
        # Look for plugin.yaml files
        for plugin_dir in self.plugin_directory.iterdir():
            if not plugin_dir.is_dir():
                continue
            
            manifest_path = plugin_dir / "plugin.yaml"
            if not manifest_path.exists():
                continue
            
            try:
                manifest = self._load_manifest(manifest_path)
                manifests.append(manifest)
                self.logger.info("plugin_discovered", plugin_name=manifest.name)
            except Exception as e:
                self.logger.error(
                    "plugin_manifest_load_failed",
                    plugin_dir=str(plugin_dir),
                    error=str(e),
                )
        
        self.logger.info("plugin_discovery_complete", num_plugins=len(manifests))
        return manifests

    def load_plugin(self, manifest: PluginManifest) -> Optional[Plugin]:
        """
        Load a plugin from its manifest.
        
        Args:
            manifest: Plugin manifest
            
        Returns:
            Loaded plugin instance or None if loading fails
        """
        self.logger.info("loading_plugin", plugin_name=manifest.name)
        
        try:
            # Resolve entry point path
            entry_point_path = self.plugin_directory / manifest.name / manifest.entry_point
            
            if not entry_point_path.exists():
                self.logger.error("plugin_entry_point_not_found", path=str(entry_point_path))
                return None
            
            # Load module
            spec = importlib.util.spec_from_file_location(
                f"plugins.{manifest.name}",
                entry_point_path,
            )
            
            if spec is None or spec.loader is None:
                self.logger.error("plugin_spec_creation_failed")
                return None
            
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Get plugin class
            if not hasattr(module, "Plugin"):
                self.logger.error("plugin_class_not_found")
                return None
            
            plugin_class = module.Plugin
            plugin = plugin_class()
            
            # Initialize plugin
            plugin.initialize(manifest.metadata)
            
            # Store loaded plugin
            self.loaded_plugins[manifest.name] = plugin
            
            self.logger.info("plugin_loaded", plugin_name=manifest.name)
            return plugin
            
        except Exception as e:
            self.logger.error("plugin_load_failed", plugin_name=manifest.name, error=str(e))
            return None

    def load_all_plugins(self) -> List[Plugin]:
        """
        Discover and load all plugins.
        
        Returns:
            List of loaded plugins
        """
        manifests = self.discover_plugins()
        
        plugins: List[Plugin] = []
        for manifest in manifests:
            plugin = self.load_plugin(manifest)
            if plugin:
                plugins.append(plugin)
        
        return plugins

    def get_plugin(self, name: str) -> Optional[Plugin]:
        """
        Get a loaded plugin by name.
        
        Args:
            name: Plugin name
            
        Returns:
            Plugin instance or None
        """
        return self.loaded_plugins.get(name)

    def unload_plugin(self, name: str) -> None:
        """
        Unload a plugin.
        
        Args:
            name: Plugin name
        """
        plugin = self.loaded_plugins.get(name)
        if plugin:
            plugin.shutdown()
            del self.loaded_plugins[name]
            self.logger.info("plugin_unloaded", plugin_name=name)

    def _load_manifest(self, manifest_path: Path) -> PluginManifest:
        """
        Load plugin manifest from YAML file.
        
        Args:
            manifest_path: Path to manifest file
            
        Returns:
            PluginManifest instance
        """
        with open(manifest_path, "r") as f:
            data = yaml.safe_load(f)
        
        return PluginManifest(
            name=data["name"],
            version=data["version"],
            description=data.get("description", ""),
            entry_point=data["entry_point"],
            dependencies=data.get("dependencies", []),
            capabilities=data.get("capabilities", []),
            metadata=data.get("metadata", {}),
        )
