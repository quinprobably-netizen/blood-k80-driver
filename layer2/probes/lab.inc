namespace drm_ffi

pub fn main() -> u8 {
    provide { std.sys.Host, DrmWorker } { lab_start(std.os.args().view_of()) }
}

priv fn lab_start(args: [str]) -> u8 needs { std.sys.Stdio, DrmWorker } {
    if args.len() != 3 || args[2] != "--on-the-spare-k80" || !(args[0] == "rewrite" || args[0] == "rebind") {
        std.sys.Stdio.eprintln("refused: expected rewrite or rebind, DEVICE, --on-the-spare-k80")
        return 2
    }
    let got = provide { LinuxKernel(args[1].clone(), CALL_LIMIT_MS, .None) } {
        try queue.reuse_lab(PATIENCE, args[0] == "rebind")
    }
    match got {
        .Ok(bytes) => {
            std.sys.Stdio.write_out(bytes.view_of()) catch { std.sys.IoError { .. } => return 1 }
            0
        }
        .Err(why) => {
            std.sys.Stdio.eprintln("reuse test failed: $why")
            if DrmWorker.quarantined() != 0 { 3 } else { 1 }
        }
    }
}
