use std::io;

#[cfg(unix)]
mod platform {
    use std::{io, mem, sync::atomic::{AtomicBool, Ordering}};

    static STOP: AtomicBool = AtomicBool::new(false);

    extern "C" fn request_stop(_: libc::c_int) {
        STOP.store(true, Ordering::Relaxed);
    }

    pub(super) struct Interrupt(libc::sigaction);

    impl Interrupt {
        pub(super) fn install() -> io::Result<Self> {
            STOP.store(false, Ordering::Relaxed);
            // The handler only sets a lock-free flag. Drop restores the
            // previous process handler before returning to the caller.
            let mut action: libc::sigaction = unsafe { mem::zeroed() };
            action.sa_sigaction = request_stop as *const () as libc::sighandler_t;
            let mut previous = mem::MaybeUninit::uninit();
            unsafe {
                libc::sigemptyset(&mut action.sa_mask);
                if libc::sigaction(libc::SIGINT, &action, previous.as_mut_ptr()) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(Self(previous.assume_init()))
            }
        }

        pub(super) fn requested(&self) -> bool {
            STOP.load(Ordering::Relaxed)
        }
    }

    impl Drop for Interrupt {
        fn drop(&mut self) {
            unsafe { libc::sigaction(libc::SIGINT, &self.0, std::ptr::null_mut()) };
        }
    }
}

pub(super) struct Interrupt {
    #[cfg(unix)]
    platform: platform::Interrupt,
}

impl Interrupt {
    pub fn install() -> io::Result<Self> {
        Ok(Self {
            #[cfg(unix)]
            platform: platform::Interrupt::install()?,
        })
    }

    pub fn requested(&self) -> bool {
        #[cfg(unix)]
        { self.platform.requested() }
        #[cfg(not(unix))]
        { false }
    }
}
