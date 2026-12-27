#include "xcl2.hpp"
#include "event_timer.hpp"
#include <vector>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <complex>

#define NX 8
#define NY 8
#define NZ 8
#define N (NX*NY*NZ)  // 512
#define NUM_RUNS 1

typedef struct {
    float real;
    float imag;
} cfloat;

std::ostream& operator<<(std::ostream& os, const cfloat& v) {
    os << "(" << v.real << ", " << v.imag << ")";
    return os;
}

// --- Software Radix-8 FFT Implementation ---
void sw_fft8(const cfloat in[8], cfloat out[8]) {
    for (int k = 0; k < 8; k++) {
        out[k] = {0, 0};
        for (int n = 0; n < 8; n++) {
            float angle = -2.0 * M_PI * k * n / 8.0;
            float c = cos(angle);
            float s = sin(angle);
            out[k].real += in[n].real * c - in[n].imag * s;
            out[k].imag += in[n].real * s + in[n].imag * c;
        }
    }
}

void sw_fft_execution(const std::vector<cfloat, aligned_allocator<cfloat>>& input, std::vector<cfloat>& output, int iterations) {
    std::vector<cfloat> s_grid(input.begin(), input.end()); 
    float checksum = 0; 

    for (int rep = 0; rep < iterations; rep++) {
        // X
        for (int z = 0; z < NZ; z++) {
            for (int y = 0; y < NY; y++) {
                int base = (z * NY * NX) + (y * NX);
                cfloat in[8], out[8];
                for(int x=0; x<8; x++) in[x] = s_grid[base + x];
                sw_fft8(in, out);
                for(int x=0; x<8; x++) s_grid[base + x] = out[x];
            }
        }
        // Y
        for (int z = 0; z < NZ; z++) {
            for (int x = 0; x < NX; x++) {
                cfloat in[8], out[8];
                for(int y=0; y<8; y++) in[y] = s_grid[(z * NY * NX) + (y * NX) + x];
                sw_fft8(in, out);
                for(int y=0; y<8; y++) s_grid[(z * NY * NX) + (y * NX) + x] = out[y];
            }
        }
        // Z
        for (int y = 0; y < NY; y++) {
            for (int x = 0; x < NX; x++) {
                cfloat in[8], out[8];
                for(int z=0; z<8; z++) in[z] = s_grid[(z * NY * NX) + (y * NX) + x];
                sw_fft8(in, out);
                for(int z=0; z<8; z++) s_grid[(z * NY * NX) + (y * NX) + x] = out[z];
            }
        }
        checksum += s_grid[0].real;
    }
    output = s_grid;
    std::cout << "SW Verification Checksum: " << checksum << std::endl;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cout << "Usage: " << argv[0] << " <xclbin>\n";
        return EXIT_FAILURE;
    }

    EventTimer et;
    std::string binaryFile = argv[1];

    // 1. Allocate Host Memory
    et.add("Allocate Memory in Host Memory");
    size_t bytes = N * sizeof(cfloat);
    std::vector<cfloat, aligned_allocator<cfloat>> input_data(N);
    std::vector<cfloat, aligned_allocator<cfloat>> hw_output(N);
    std::vector<cfloat> sw_result(N);
    et.finish();

    // 2. Fill Buffers
    et.add("Fill the buffers");
    for (int i = 0; i < N; i++) {
        input_data[i] = {static_cast<float>(i % 16), 0.0f};
        hw_output[i] = {0.0f, 0.0f};
    }
    et.finish();

    // 3. Software Run
    et.add("Software run (x1000)");
    sw_fft_execution(input_data, sw_result, NUM_RUNS);
    et.finish();

    // 4. OpenCL Setup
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
    for (unsigned int i = 0; i < devices.size(); i++) {
        auto device = devices[i];
        OCL_CHECK(err, context = cl::Context(device, nullptr, nullptr, nullptr, &err));
        OCL_CHECK(err, q = cl::CommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err));
        cl::Program program(context, {device}, bins, nullptr, &err);
        if (err == CL_SUCCESS) {
            OCL_CHECK(err, krnl = cl::Kernel(program, "fft3d_forward_hls", &err));
            valid_device = true;
            break;
        }
    }
    if (!valid_device) exit(EXIT_FAILURE);
    et.finish();

    // 5. Buffer Allocation & H2D
    et.add("Allocate Buffer in Global Memory");
    OCL_CHECK(err, cl::Buffer buffer_data(context, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, bytes, input_data.data(), &err));
    et.finish();

    OCL_CHECK(err, err = krnl.setArg(0, buffer_data));

    et.add("Copy input data to device global memory (H2D)");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_data}, 0));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    // 6. Launch the Kernel (x1)
    et.add("Launch the Kernel (x1000)");
    OCL_CHECK(err, err = q.enqueueTask(krnl));
    OCL_CHECK(err, err = q.finish()); 
    et.finish();

    // 7. D2H
    et.add("Copy Result from Device Memory to Host Local Memory (D2H)");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_data}, CL_MIGRATE_MEM_OBJECT_HOST));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    // 8. Comparison
    et.add("Compare results of the Device to the simulation");
    int match = 0;
    const float atol = 1e-3f; 
    for (int i = 0; i < N; i++) {
        if (std::abs(input_data[i].real - sw_result[i].real) > atol || 
            std::abs(input_data[i].imag - sw_result[i].imag) > atol) {
            match = 1; break;
        }
    }
    et.finish();

    std::cout << "----------------- Key execution times -----------------\n";
    et.print();
    std::cout << "TEST " << (match ? "FAILED" : "PASSED") << std::endl;

    return (match ? EXIT_FAILURE : EXIT_SUCCESS);
}
