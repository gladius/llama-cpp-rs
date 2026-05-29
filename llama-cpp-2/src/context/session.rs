//! utilities for working with session files

use crate::context::LlamaContext;
use crate::token::LlamaToken;
use std::ffi::{CString, NulError};
use std::path::{Path, PathBuf};

/// Failed to save a sequence state file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum SaveSeqStateError {
    /// llama.cpp failed to save the sequence state file
    #[error("Failed to save sequence state file")]
    FailedToSave,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),
}

/// Failed to load a sequence state file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LoadSeqStateError {
    /// llama.cpp failed to load the sequence state file
    #[error("Failed to load sequence state file")]
    FailedToLoad,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),

    /// Insufficient max length
    #[error("max_length is not large enough to hold {n_out} (was {max_tokens})")]
    InsufficientMaxLength {
        /// The length of the loaded sequence
        n_out: usize,
        /// The maximum length
        max_tokens: usize,
    },
}

/// Failed to save a Session file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum SaveSessionError {
    /// llama.cpp failed to save the session file
    #[error("Failed to save session file")]
    FailedToSave,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),
}

/// Failed to load a Session file
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum LoadSessionError {
    /// llama.cpp failed to load the session file
    #[error("Failed to load session file")]
    FailedToLoad,

    /// null byte in string
    #[error("null byte in string {0}")]
    NullError(#[from] NulError),

    /// failed to convert path to str
    #[error("failed to convert path {0} to str")]
    PathToStrError(PathBuf),

    /// Insufficient max length
    #[error("max_length is not large enough to hold {n_out} (was {max_tokens})")]
    InsufficientMaxLength {
        /// The length of the session file
        n_out: usize,
        /// The maximum length
        max_tokens: usize,
    },
}

impl LlamaContext<'_> {
    /// Save the current session to a file.
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to save to.
    /// * `tokens` - The tokens to associate the session with. This should be a prefix of a sequence of tokens that the context has processed, so that the relevant KV caches are already filled.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to save the session file.
    #[deprecated(since = "0.1.136", note = "Use `state_save_file` instead")]
    pub fn save_session_file(
        &self,
        path_session: impl AsRef<Path>,
        tokens: &[LlamaToken],
    ) -> Result<(), SaveSessionError> {
        let path = path_session.as_ref();
        let path = path
            .to_str()
            .ok_or_else(|| SaveSessionError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;

        if unsafe {
            llama_cpp_sys_2::llama_save_session_file(
                self.context.as_ptr(),
                cstr.as_ptr(),
                tokens.as_ptr().cast::<llama_cpp_sys_2::llama_token>(),
                tokens.len(),
            )
        } {
            Ok(())
        } else {
            Err(SaveSessionError::FailedToSave)
        }
    }
    /// Load a session file into the current context.
    ///
    /// You still need to pass the returned tokens to the context for inference to work. What this function buys you is that the KV caches are already filled with the relevant data.
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to load from. It must be a session file from a compatible context, otherwise the function will error.
    /// * `max_tokens` - The maximum token length of the loaded session. If the session was saved with a longer length, the function will error.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to load the session file. (e.g. the file does not exist, is not a session file, etc.)
    #[deprecated(since = "0.1.136", note = "Use `state_load_file` instead")]
    pub fn load_session_file(
        &mut self,
        path_session: impl AsRef<Path>,
        max_tokens: usize,
    ) -> Result<Vec<LlamaToken>, LoadSessionError> {
        let path = path_session.as_ref();
        let path = path
            .to_str()
            .ok_or(LoadSessionError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let mut tokens: Vec<LlamaToken> = Vec::with_capacity(max_tokens);
        let mut n_out = 0;

        // SAFETY: cast is valid as LlamaToken is repr(transparent)
        let tokens_out = tokens.as_mut_ptr().cast::<llama_cpp_sys_2::llama_token>();

        let load_session_success = unsafe {
            llama_cpp_sys_2::llama_load_session_file(
                self.context.as_ptr(),
                cstr.as_ptr(),
                tokens_out,
                max_tokens,
                &mut n_out,
            )
        };
        if load_session_success {
            if n_out > max_tokens {
                return Err(LoadSessionError::InsufficientMaxLength { n_out, max_tokens });
            }
            // SAFETY: we checked that n_out <= max_tokens and llama.cpp promises that n_out tokens will be written
            unsafe {
                tokens.set_len(n_out);
            }
            Ok(tokens)
        } else {
            Err(LoadSessionError::FailedToLoad)
        }
    }

    /// Save the full state to a file.
    ///
    /// This is the non-deprecated replacement for [`save_session_file`](Self::save_session_file).
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to save to.
    /// * `tokens` - The tokens to associate the state with. This should be a prefix of a sequence
    ///   of tokens that the context has processed, so that the relevant KV caches are already filled.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to save
    /// the state file.
    pub fn state_save_file(
        &self,
        path_session: impl AsRef<Path>,
        tokens: &[LlamaToken],
    ) -> Result<(), SaveSessionError> {
        let path = path_session.as_ref();
        let path = path
            .to_str()
            .ok_or_else(|| SaveSessionError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;

        if unsafe {
            llama_cpp_sys_2::llama_state_save_file(
                self.context.as_ptr(),
                cstr.as_ptr(),
                tokens.as_ptr().cast::<llama_cpp_sys_2::llama_token>(),
                tokens.len(),
            )
        } {
            Ok(())
        } else {
            Err(SaveSessionError::FailedToSave)
        }
    }

    /// Load a state file into the current context.
    ///
    /// This is the non-deprecated replacement for [`load_session_file`](Self::load_session_file).
    ///
    /// You still need to pass the returned tokens to the context for inference to work. What this
    /// function buys you is that the KV caches are already filled with the relevant data.
    ///
    /// # Parameters
    ///
    /// * `path_session` - The file to load from. It must be a state file from a compatible context,
    ///   otherwise the function will error.
    /// * `max_tokens` - The maximum token length of the loaded state. If the state was saved with a
    ///   longer length, the function will error.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to load
    /// the state file.
    pub fn state_load_file(
        &mut self,
        path_session: impl AsRef<Path>,
        max_tokens: usize,
    ) -> Result<Vec<LlamaToken>, LoadSessionError> {
        let path = path_session.as_ref();
        let path = path
            .to_str()
            .ok_or(LoadSessionError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let mut tokens: Vec<LlamaToken> = Vec::with_capacity(max_tokens);
        let mut n_out = 0;

        // SAFETY: cast is valid as LlamaToken is repr(transparent)
        let tokens_out = tokens.as_mut_ptr().cast::<llama_cpp_sys_2::llama_token>();

        let success = unsafe {
            llama_cpp_sys_2::llama_state_load_file(
                self.context.as_ptr(),
                cstr.as_ptr(),
                tokens_out,
                max_tokens,
                &mut n_out,
            )
        };
        if success {
            if n_out > max_tokens {
                return Err(LoadSessionError::InsufficientMaxLength { n_out, max_tokens });
            }
            // SAFETY: we checked that n_out <= max_tokens and llama.cpp promises that n_out tokens will be written
            unsafe {
                tokens.set_len(n_out);
            }
            Ok(tokens)
        } else {
            Err(LoadSessionError::FailedToLoad)
        }
    }

    /// Save state for a single sequence to a file.
    ///
    /// This enables saving state for individual sequences, which is useful for multi-sequence
    /// inference scenarios.
    ///
    /// # Parameters
    ///
    /// * `filepath` - The file to save to.
    /// * `seq_id` - The sequence ID whose state to save.
    /// * `tokens` - The tokens to associate with the saved state.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to save
    /// the sequence state file.
    ///
    /// # Returns
    ///
    /// The number of bytes written on success.
    pub fn state_seq_save_file(
        &self,
        filepath: impl AsRef<Path>,
        seq_id: i32,
        tokens: &[LlamaToken],
    ) -> Result<usize, SaveSeqStateError> {
        let path = filepath.as_ref();
        let path = path
            .to_str()
            .ok_or_else(|| SaveSeqStateError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;

        let bytes_written = unsafe {
            llama_cpp_sys_2::llama_state_seq_save_file(
                self.context.as_ptr(),
                cstr.as_ptr(),
                seq_id,
                tokens.as_ptr().cast::<llama_cpp_sys_2::llama_token>(),
                tokens.len(),
            )
        };

        if bytes_written == 0 {
            Err(SaveSeqStateError::FailedToSave)
        } else {
            Ok(bytes_written)
        }
    }

    /// Load state for a single sequence from a file.
    ///
    /// This enables loading state for individual sequences, which is useful for multi-sequence
    /// inference scenarios.
    ///
    /// # Parameters
    ///
    /// * `filepath` - The file to load from.
    /// * `dest_seq_id` - The destination sequence ID to load the state into.
    /// * `max_tokens` - The maximum number of tokens to read.
    ///
    /// # Errors
    ///
    /// Fails if the path is not a valid utf8, is not a valid c string, or llama.cpp fails to load
    /// the sequence state file.
    ///
    /// # Returns
    ///
    /// A tuple of `(tokens, bytes_read)` on success.
    pub fn state_seq_load_file(
        &mut self,
        filepath: impl AsRef<Path>,
        dest_seq_id: i32,
        max_tokens: usize,
    ) -> Result<(Vec<LlamaToken>, usize), LoadSeqStateError> {
        let path = filepath.as_ref();
        let path = path
            .to_str()
            .ok_or(LoadSeqStateError::PathToStrError(path.to_path_buf()))?;

        let cstr = CString::new(path)?;
        let mut tokens: Vec<LlamaToken> = Vec::with_capacity(max_tokens);
        let mut n_out = 0;

        // SAFETY: cast is valid as LlamaToken is repr(transparent)
        let tokens_out = tokens.as_mut_ptr().cast::<llama_cpp_sys_2::llama_token>();

        let bytes_read = unsafe {
            llama_cpp_sys_2::llama_state_seq_load_file(
                self.context.as_ptr(),
                cstr.as_ptr(),
                dest_seq_id,
                tokens_out,
                max_tokens,
                &mut n_out,
            )
        };

        if bytes_read == 0 {
            return Err(LoadSeqStateError::FailedToLoad);
        }

        if n_out > max_tokens {
            return Err(LoadSeqStateError::InsufficientMaxLength { n_out, max_tokens });
        }

        // SAFETY: we checked that n_out <= max_tokens and llama.cpp promises that n_out tokens will be written
        unsafe {
            tokens.set_len(n_out);
        }

        Ok((tokens, bytes_read))
    }

    /// Returns the maximum size in bytes of the state (rng, logits, embedding
    /// and `kv_cache`) - will often be smaller after compacting tokens
    #[must_use]
    pub fn get_state_size(&self) -> usize {
        unsafe { llama_cpp_sys_2::llama_get_state_size(self.context.as_ptr()) }
    }

    /// Copies the state to the specified destination address.
    ///
    /// Returns the number of bytes copied
    ///
    /// # Safety
    ///
    /// Destination needs to have allocated enough memory.
    pub unsafe fn copy_state_data(&self, dest: *mut u8) -> usize {
        unsafe { llama_cpp_sys_2::llama_copy_state_data(self.context.as_ptr(), dest) }
    }

    /// Set the state reading from the specified address
    /// Returns the number of bytes read
    ///
    /// # Safety
    ///
    /// help wanted: not entirely sure what the safety requirements are here.
    pub unsafe fn set_state_data(&mut self, src: &[u8]) -> usize {
        unsafe { llama_cpp_sys_2::llama_set_state_data(self.context.as_ptr(), src.as_ptr()) }
    }

    /// Get size needed for per-sequence state save with flags.
    pub fn get_state_seq_size_ext(&self, seq_id: i32, flags: u32) -> usize {
        // llama_state_seq_get_size_ext might not be in bindgen — declare manually
        extern "C" {
            fn llama_state_seq_get_size_ext(
                ctx: *mut std::ffi::c_void, seq_id: i32, flags: u32,
            ) -> usize;
        }
        unsafe { llama_state_seq_get_size_ext(self.context.as_ptr() as *mut _, seq_id, flags) }
    }

    /// Save per-sequence state with flags. flags=1 for PARTIAL_ONLY (recurrent only).
    pub unsafe fn save_state_seq_ext(&self, dst: *mut u8, size: usize, seq_id: i32, flags: u32) -> usize {
        extern "C" {
            fn llama_state_seq_get_data_ext(
                ctx: *mut std::ffi::c_void, dst: *mut u8, size: usize,
                seq_id: i32, flags: u32,
            ) -> usize;
        }
        unsafe { llama_state_seq_get_data_ext(self.context.as_ptr() as *mut _, dst, size, seq_id, flags) }
    }

    /// Restore per-sequence state with flags. flags=1 for PARTIAL_ONLY (recurrent only).
    pub unsafe fn restore_state_seq_ext(&mut self, src: *const u8, size: usize, seq_id: i32, flags: u32) -> usize {
        extern "C" {
            fn llama_state_seq_set_data_ext(
                ctx: *mut std::ffi::c_void, src: *const u8, size: usize,
                seq_id: i32, flags: u32,
            ) -> usize;
        }
        unsafe { llama_state_seq_set_data_ext(self.context.as_ptr() as *mut _, src, size, seq_id, flags) }
    }

    // ═══════════════════════════════════════════════
    // Membrane — neural memory substrate
    // ═══════════════════════════════════════════════

    /// Extract per-layer K/V from the KV cache into a membrane context.
    /// Returns an opaque pointer to the membrane context, or null on failure.
    /// The caller must free the returned context with `membrane_free`.
    pub fn membrane_extract(&self, seq_id: i32) -> *mut std::ffi::c_void {
        extern "C" {
            fn llama_membrane_extract(
                ctx: *mut std::ffi::c_void, seq_id: i32,
            ) -> *mut std::ffi::c_void;
        }
        unsafe { llama_membrane_extract(self.context.as_ptr() as *mut _, seq_id) }
    }

    /// Activate a membrane context — future decodes inject its K/V into attention layers.
    pub fn membrane_activate(&mut self, mem_ctx: *mut std::ffi::c_void) {
        extern "C" {
            fn llama_membrane_activate(
                ctx: *mut std::ffi::c_void, mem_ctx: *mut std::ffi::c_void,
            );
        }
        unsafe { llama_membrane_activate(self.context.as_ptr() as *mut _, mem_ctx) }
    }

    /// Deactivate membrane (stop injecting memory K/V).
    pub fn membrane_deactivate(&mut self) {
        extern "C" {
            fn llama_membrane_deactivate(ctx: *mut std::ffi::c_void);
        }
        unsafe { llama_membrane_deactivate(self.context.as_ptr() as *mut _) }
    }

    /// Get the number of memory tokens in a membrane context.
    pub fn membrane_n_tokens(mem_ctx: *const std::ffi::c_void) -> i32 {
        extern "C" {
            fn llama_membrane_n_tokens(mem_ctx: *const std::ffi::c_void) -> i32;
        }
        unsafe { llama_membrane_n_tokens(mem_ctx) }
    }

    /// Free a membrane context.
    pub fn membrane_free(mem_ctx: *mut std::ffi::c_void) {
        extern "C" {
            fn llama_membrane_free(mem_ctx: *mut std::ffi::c_void);
        }
        unsafe { llama_membrane_free(mem_ctx) }
    }

    /// Merge two membrane contexts into a new combined one.
    /// K/V from both are concatenated along the token dimension.
    /// Returns null on failure.
    pub fn membrane_merge(a: *const std::ffi::c_void, b: *const std::ffi::c_void) -> *mut std::ffi::c_void {
        extern "C" {
            fn llama_membrane_merge(a: *const std::ffi::c_void, b: *const std::ffi::c_void) -> *mut std::ffi::c_void;
        }
        unsafe { llama_membrane_merge(a, b) }
    }

    /// Get the total bytes needed to serialize a membrane context.
    pub fn membrane_serialize_size(mem_ctx: *const std::ffi::c_void) -> usize {
        extern "C" {
            fn llama_membrane_serialize_size(mem_ctx: *const std::ffi::c_void) -> usize;
        }
        unsafe { llama_membrane_serialize_size(mem_ctx) }
    }

    /// Serialize membrane to a byte buffer.
    /// Returns true on success.
    pub fn membrane_serialize(mem_ctx: *const std::ffi::c_void, buf: *mut u8, buf_size: usize) -> bool {
        extern "C" {
            fn llama_membrane_serialize(mem_ctx: *const std::ffi::c_void, buf: *mut u8, buf_size: usize) -> bool;
        }
        unsafe { llama_membrane_serialize(mem_ctx, buf, buf_size) }
    }

    /// Deserialize membrane from a byte buffer.
    /// Returns a new membrane context (caller must free), or null on failure.
    pub fn membrane_deserialize(buf: *const u8, buf_size: usize) -> *mut std::ffi::c_void {
        extern "C" {
            fn llama_membrane_deserialize(buf: *const u8, buf_size: usize) -> *mut std::ffi::c_void;
        }
        unsafe { llama_membrane_deserialize(buf, buf_size) }
    }

    /// Create a new membrane containing only the selected layers' K/V data.
    /// Returns a new membrane context (caller must free), or null on failure.
    pub fn membrane_select_layers(mem_ctx: *const std::ffi::c_void, layer_ids: *const i32, n_layers: i32) -> *mut std::ffi::c_void {
        extern "C" {
            fn llama_membrane_select_layers(mem_ctx: *const std::ffi::c_void, layer_ids: *const i32, n_layers: i32) -> *mut std::ffi::c_void;
        }
        unsafe { llama_membrane_select_layers(mem_ctx, layer_ids, n_layers) }
    }
}
