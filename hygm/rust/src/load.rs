//! Model files on disk, with their imports (docs/contract.md, 4.12): hygm's `ManualStrategy`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{ErrorCode, ModelError};
use crate::json::parse_yaml;
use crate::reader::{model_from_value, ImportResolver};
use crate::types::Model;

/// Read and validate the model file at `path`, YAML or JSON, in either format version.
///
/// `imports` paths are relative to the importing file and resolved
/// transitively. Each file is read once per call, so a diamond of imports
/// resolves to one declaration of each type.
///
/// # Errors
/// `invalid_format` when the file can't be read or parsed; `unknown_model`
/// for an import that can't be read; `import_cycle` for a file that imports
/// itself, directly or through others; the imported file's own codes when it
/// is invalid; otherwise as [`model_from_value`].
pub fn load_model(path: impl AsRef<Path>) -> Result<Model, ModelError> {
    Loader::default().load(path.as_ref(), &[])
}

#[derive(Default)]
struct Loader {
    cache: HashMap<PathBuf, Arc<Model>>,
}

impl Loader {
    fn load(&mut self, path: &Path, stack: &[PathBuf]) -> Result<Model, ModelError> {
        let code = if stack.is_empty() { ErrorCode::InvalidFormat } else { ErrorCode::UnknownModel };
        let text = fs::read_to_string(path)
            .map_err(|e| ModelError::new(code, format!("Could not read ontology file {}: {e}", path.display())))?;
        let raw = parse_yaml(&text).map_err(|e| {
            ModelError::new(ErrorCode::InvalidFormat, format!("Invalid YAML in ontology file {}: {e}", path.display()))
        })?;
        let mut importing = stack.to_vec();
        importing.push(canonical(path));
        let mut resolver = FileResolver { loader: self, path, importing: &importing };
        model_from_value(&raw, &format!("file {}", path.display()), Some(&mut resolver))
    }
}

/// Resolves `imports` paths written in the model file at `path`, as [`load_model`] does.
///
/// For a model or an operation held as data whose paths are relative to a
/// file, such as a model read back after writing it, or a `set_imports`
/// operation stored beside its model. A path that names no file is
/// `unknown_model`, a cycle back to `path` is `import_cycle`, and each file
/// is read once per resolver.
pub struct FileImports {
    loader: Loader,
    path: PathBuf,
}

impl FileImports {
    /// A resolver for the imports of the model file at `path`; the file itself needn't exist.
    pub fn new(path: impl AsRef<Path>) -> Self {
        FileImports { loader: Loader::default(), path: path.as_ref().to_path_buf() }
    }
}

impl ImportResolver for FileImports {
    fn resolve(&mut self, relative: &str) -> Result<Arc<Model>, ModelError> {
        let importing = [canonical(&self.path)];
        FileResolver { loader: &mut self.loader, path: &self.path, importing: &importing }.resolve(relative)
    }
}

/// Resolves one file's imports against its own directory.
struct FileResolver<'a> {
    loader: &'a mut Loader,
    path: &'a Path,
    importing: &'a [PathBuf],
}

impl ImportResolver for FileResolver<'_> {
    fn resolve(&mut self, relative: &str) -> Result<Arc<Model>, ModelError> {
        let target = canonical(&self.path.parent().unwrap_or(Path::new(".")).join(relative));
        if let Some(at) = self.importing.iter().position(|p| *p == target) {
            let chain: Vec<String> =
                self.importing[at..].iter().chain([&target]).map(|p| p.display().to_string()).collect();
            return Err(ModelError::new(
                ErrorCode::ImportCycle,
                format!("Ontology file {} imports form a cycle: {}", self.path.display(), chain.join(" -> ")),
            ));
        }
        if let Some(model) = self.loader.cache.get(&target) {
            return Ok(Arc::clone(model));
        }
        if !target.is_file() {
            return Err(ModelError::new(
                ErrorCode::UnknownModel,
                format!("Ontology file {} imports {relative:?}: no file {}", self.path.display(), target.display()),
            ));
        }
        let model = Arc::new(self.loader.load(&target, self.importing)?);
        self.loader.cache.insert(target, Arc::clone(&model));
        Ok(model)
    }
}

/// `path` absolute with symlinks resolved, or as given when it doesn't exist.
fn canonical(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}
