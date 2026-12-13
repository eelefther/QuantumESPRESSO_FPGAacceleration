#include "xcl2.hpp"
#include "event_timer.hpp"
#include <vector>
#include <iostream>

#define NX 8
#define NY 8
#define NZ 8
#define N (NX*NY*NZ) 

typedef struct {
    float real;
    float imag;
} cfloat;

bool operator!=(const cfloat& a, const cfloat& b) {
    return (a.real != b.real) || (a.imag != b.imag);
}
std::ostream& operator<<(std::ostream& os, const cfloat& val) {
    os << "(" << val.real << ", " << val.imag << ")";
    return os;
}

static inline cfloat add(cfloat a, cfloat b) { return {a.real + b.real, a.imag + b.imag}; }
static inline cfloat sub(cfloat a, cfloat b) { return {a.real - b.real, a.imag - b.imag}; }
static inline cfloat mul_minus_i(cfloat a) { return {a.imag, -a.real}; }

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cout << "Usage: " << argv[0] << " <XCLBIN File>\n";
        return EXIT_FAILURE;
    }

    EventTimer et;
    std::string binaryFile = argv[1];

    et.add("Allocate Memory in Host Memory");
    std::vector<cfloat, aligned_allocator<cfloat>> input_data(N);
    std::vector<cfloat, aligned_allocator<cfloat>> output_data(N);
    std::vector<cfloat> sw_result(N);
    et.finish();

    et.add("Fill the buffers");
    for (int i = 0; i < N; i++) {
        input_data[i]  = {static_cast<float>(i), 0.0f};
        output_data[i] = {0.0f, 0.0f};
    }
    et.finish();

    // ---------------- Software reference ----------------
    et.add("Software run (x1)");

    // load input -> buf0
    cfloat buf0[NZ][NY][NX];
    cfloat buf1[NZ][NY][NX];
    cfloat buf2[NZ][NY][NX];
    cfloat buf3[NZ][NY][NX];

    for (int z = 0; z < NZ; z++)
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++)
                buf0[z][y][x] = input_data[z * NY * NX + y * NX + x];

    auto fft4 = [](const cfloat in[4], cfloat out[4]) {
        cfloat t0 = add(in[0], in[2]);
        cfloat t1 = add(in[1], in[3]);
        cfloat t2 = sub(in[0], in[2]);
        cfloat t3 = mul_minus_i(sub(in[1], in[3]));
        out[0] = add(t0, t1);
        out[1] = add(t2, t3);
        out[2] = sub(t0, t1);
        out[3] = sub(t2, t3);
    };

    // X
    for (int z = 0; z < NZ; z++)
        for (int y = 0; y < NY; y++) {
            cfloat in[4], out[4];
            for (int x = 0; x < NX; x++) in[x] = buf0[z][y][x];
            fft4(in, out);
            for (int x = 0; x < NX; x++) buf1[z][y][x] = out[x];
        }

    // Y
    for (int z = 0; z < NZ; z++)
        for (int x = 0; x < NX; x++) {
            cfloat in[4], out[4];
            for (int y = 0; y < NY; y++) in[y] = buf1[z][y][x];
            fft4(in, out);
            for (int y = 0; y < NY; y++) buf2[z][y][x] = out[y];
        }

    // Z
    for (int y = 0; y < NY; y++)
        for (int x = 0; x < NX; x++) {
            cfloat in[4], out[4];
            for (int z = 0; z < NZ; z++) in[z] = buf2[z][y][x];
            fft4(in, out);
            for (int z = 0; z < NZ; z++) buf3[z][y][x] = out[z];
        }

    for (int z = 0; z < NZ; z++)
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++)
                sw_result[z * NY * NX + y * NX + x] = buf3[z][y][x];

    et.finish();

    // --------------------------- OpenCL ---------------------------
    et.add("OpenCL host code");
    cl_int err;
    cl::CommandQueue q;
    cl::Context context;
    cl::Kernel krnl;
    auto devices = xcl::get_xil_devices();
    et.finish();

    et.add("Load Binary File to Alveo U200");
    auto fileBuf = xcl::read_binary_file(binaryFile);
    cl::Program::Binaries bins{{fileBuf.data(), fileBuf.size()}};

    bool valid_device = false;
    cl::Device device;

    for (unsigned int i = 0; i < devices.size(); i++) {
        device = devices[i];
        OCL_CHECK(err, context = cl::Context(device, nullptr, nullptr, nullptr, &err));
        OCL_CHECK(err, q = cl::CommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err));

        std::cout << "Trying to program device[" << i << "]: "
                  << device.getInfo<CL_DEVICE_NAME>() << std::endl;

        cl::Program program(context, {device}, bins, nullptr, &err);
        if (err != CL_SUCCESS) {
            std::cout << "Failed to program device[" << i << "] with xclbin file!\n";
        } else {
            std::cout << "Device[" << i << "]: program successful!\n";
            OCL_CHECK(err, krnl = cl::Kernel(program, "fft3d_forward_hls", &err));
            valid_device = true;
            break;
        }
    }
    if (!valid_device) {
        std::cout << "Failed to program any device found, exit!\n";
        return EXIT_FAILURE;
    }
    et.finish();

    et.add("Allocate Buffer in Global Memory");

    size_t buffer_size_bytes = N * sizeof(cfloat);
    OCL_CHECK(err, cl::Buffer buffer_data(
        context,
        CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE,
        buffer_size_bytes,
        input_data.data(),
        &err
    ));
    et.finish();

    et.add("Set the Kernel Arguments");
    int nargs = 0;
    OCL_CHECK(err, err = krnl.setArg(nargs++, buffer_data));
    et.finish();

    et.add("Copy input data to device global memory (H2D)");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_data}, 0));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    et.add("Launch the Kernel");
    OCL_CHECK(err, err = q.enqueueTask(krnl));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    et.add("Copy Result from Device Global Memory to Host Local Memory (D2H)");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_data}, CL_MIGRATE_MEM_OBJECT_HOST));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    // Copy out for compare 
    for (int i = 0; i < N; ++i) output_data[i] = input_data[i];

    et.add("Compare the results of the Device to the simulation");
    int match = 0;
    for (int i = 0; i < N; i++) {
        if (output_data[i] != sw_result[i]) {
            std::cout << "Error: Result mismatch\n";
            std::cout << "i = " << i
                      << " CPU result = " << sw_result[i]
                      << " Device result = " << output_data[i]
                      << std::endl;
            match = 1;
            break;
        }
    }
    et.finish();

    std::cout << "----------------- Key execution times -----------------\n";
    et.print();
    std::cout << "TEST " << (match ? "FAILED" : "PASSED") << std::endl;

    return (match ? EXIT_FAILURE : EXIT_SUCCESS);
}
