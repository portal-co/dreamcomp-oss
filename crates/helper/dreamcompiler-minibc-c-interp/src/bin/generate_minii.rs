use dreamcompiler_minibc_c_interp::{CCodegenConfig, CInterpreterCompiler, MiniBc};

fn main() {
    let mut compiler = CInterpreterCompiler::with_config(CCodegenConfig {
        function_name: "mn_interpret".into(),
        result_struct_name: "MnResult".into(),
        store_size: 256,
        num_registers: 256,
        exit_opcode: 0xFF,
    });
    compiler.add_opcode_enum::<MiniBc>();
    let src = compiler.generate();
    let portal_log = dreamcompiler_log::LlmtrimLogger::from_env();
    let out = if portal_log.autominify {
        dreamcompiler_log::minify_c(&src)
    } else {
        src
    };
    println!("{}", out);
}
