#include "xcl2.hpp"
#include "event_timer.hpp"
#include <vector>
#include <iostream>
#include <cmath>

#define NX 32
#define NY 32
#define NZ 32

typedef struct {
    float real;
    float imag;
} cfloat;

static inline cfloat add(cfloat a, cfloat b) { return {a.real + b.real, a.imag + b.imag}; }
static inline cfloat sub(cfloat a, cfloat b) { return {a.real - b.real, a.imag - b.imag}; }
static inline cfloat mul_scalar(cfloat a, float s) { return {a.real * s, a.imag * s}; }
static inline cfloat mul_minus_i(cfloat a) { return {a.imag, -a.real}; }
static inline bool operator!=(const cfloat& a, const cfloat& b) { return (a.real != b.real) || (a.imag != b.imag); }
static inline std::ostream& operator<<(std::ostream& os, const cfloat& v) { os << "(" << v.real << ", " << v.imag << ")"; return os; }

#define NGRID     (NX * NY * NZ)   
#define N_PW      (NX * NY * NZ)   
#define DATA_SIZE N_PW             

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cout << "Usage: " << argv[0] << " <XCLBIN File>" << std::endl;
        return EXIT_FAILURE;
    }

    EventTimer et;
    std::string binaryFile = argv[1];

    et.add("Allocate Memory in Host Memory");
    std::vector<cfloat> sw_result(DATA_SIZE);
    std::vector<cfloat, aligned_allocator<cfloat>> input_data(DATA_SIZE);
    std::vector<cfloat, aligned_allocator<cfloat>> output_data(DATA_SIZE);
    std::vector<float,  aligned_allocator<float>> vgrid(NGRID);
    std::vector<int,    aligned_allocator<int>>   igk(N_PW);
    et.finish();

    et.add("Fill the buffers");
    for (int i = 0; i < DATA_SIZE; i++) {
        input_data[i]  = { static_cast<float>(i), 0.0f };
        output_data[i] = { 0.0f, 0.0f };
    }
    for (int i = 0; i < NGRID; ++i) {
        vgrid[i] = 0.5f + 0.5f * std::cos(0.1f * static_cast<float>(i));
    }
    for (int g = 0; g < N_PW; ++g) {
        igk[g] = g + 1;
    }
    et.finish();

    et.add("Software run");
    {
        cfloat buf0[NZ][NY][NX];
        cfloat buf1[NZ][NY][NX];
        cfloat buf2[NZ][NY][NX];
        cfloat buf3[NZ][NY][NX];

        for (int z = 0; z < NZ; z++)
            for (int y = 0; y < NY; y++)
                for (int x = 0; x < NX; x++)
                    buf0[z][y][x] = {0.0f, 0.0f};

        for (int g = 0; g < N_PW; ++g) {
            int grid = igk[g] - 1;
            int z = grid / (NY * NX);
            int y = (grid / NX) % NY;
            int x = grid % NX;
            buf0[z][y][x] = input_data[g];
        }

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

        for (int z = 0; z < NZ; z++)
            for (int y = 0; y < NY; y++) {
                cfloat in[4], out[4];
                for (int x = 0; x < NX; x++) in[x] = buf0[z][y][x];
                fft4(in, out);
                for (int x = 0; x < NX; x++) buf1[z][y][x] = out[x];
            }
        for (int z = 0; z < NZ; z++)
            for (int x = 0; x < NX; x++) {
                cfloat in[4], out[4];
                for (int y = 0; y < NY; y++) in[y] = buf1[z][y][x];
                fft4(in, out);
                for (int y = 0; y < NY; y++) buf2[z][y][x] = out[y];
            }
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++) {
                cfloat in[4], out[4];
                for (int z = 0; z < NZ; z++) in[z] = buf2[z][y][x];
                fft4(in, out);
                for (int z = 0; z < NZ; z++) buf3[z][y][x] = out[z];
            }

        const float invN = 1.0f / static_cast<float>(NGRID);
        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x)
                    buf3[z][y][x] = mul_scalar(buf3[z][y][x], invN);

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    int lin = z * NY * NX + y * NX + x;
                    buf3[z][y][x] = mul_scalar(buf3[z][y][x], vgrid[lin]);
                }

        for (int z = 0; z < NZ; z++)
            for (int y = 0; y < NY; y++) {
                cfloat in[4], out[4];
                for (int x = 0; x < NX; x++) in[x] = buf3[z][y][x];
                fft4(in, out);
                for (int x = 0; x < NX; x++) buf0[z][y][x] = out[x];
            }
        for (int z = 0; z < NZ; z++)
            for (int x = 0; x < NX; x++) {
                cfloat in[4], out[4];
                for (int y = 0; y < NY; y++) in[y] = buf0[z][y][x];
                fft4(in, out);
                for (int y = 0; y < NY; y++) buf1[z][y][x] = out[y];
            }
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++) {
                cfloat in[4], out[4];
                for (int z = 0; z < NZ; z++) in[z] = buf1[z][y][x];
                fft4(in, out);
                for (int z = 0; z < NZ; z++) buf2[z][y][x] = out[z];
            }

        for (int g = 0; g < N_PW; ++g) {
            int grid = igk[g] - 1;
            int z = grid / (NY * NX);
            int y = (grid / NX) % NY;
            int x = grid % NX;
            sw_result[g] = buf2[z][y][x];
        }
    }
    et.finish();

    et.add("OpenCL host code");
    cl_int err;
    cl::CommandQueue q;
    cl::Context context;
    cl::Kernel krnl_vector_add;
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
        std::cout << "Trying to program device[" << i << "]: " << device.getInfo<CL_DEVICE_NAME>() << std::endl;
        cl::Program program(context, {device}, bins, nullptr, &err);
        if (err != CL_SUCCESS) {
            std::cout << "Failed to program device[" << i << "] with xclbin file!\n";
        } else {
            std::cout << "Device[" << i << "]: program successful!\n";
            OCL_CHECK(err, krnl_vector_add = cl::Kernel(program, "vloc_psi_hls", &err));
            valid_device = true;
            break;
        }
    }
    if (!valid_device) {
        std::cout << "Failed to program any device found, exit!\n";
        exit(EXIT_FAILURE);
    }
    et.finish();

    et.add("Allocate Buffer in Global Memory");
    size_t buffer_psi_bytes = DATA_SIZE * sizeof(cfloat);
    size_t buffer_v_bytes   = NGRID     * sizeof(float);
    size_t buffer_k_bytes   = N_PW      * sizeof(int);
    OCL_CHECK(err, cl::Buffer buffer_data(
        context, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE,
        buffer_psi_bytes, input_data.data(), &err
    ));
    OCL_CHECK(err, cl::Buffer buffer_v(
        context, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,
        buffer_v_bytes, vgrid.data(), &err
    ));
    OCL_CHECK(err, cl::Buffer buffer_igk(
        context, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,
        buffer_k_bytes, igk.data(), &err
    ));
    et.finish();

    et.add("Set the Kernel Arguments");
    {
        int nargs = 0;
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, buffer_data));
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, buffer_v));
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, buffer_igk));
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, (int)DATA_SIZE));
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, (int)NX));
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, (int)NY));
        OCL_CHECK(err, err = krnl_vector_add.setArg(nargs++, (int)NZ));
    }
    et.finish();

    et.add("Copy input data to device global memory");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_data, buffer_v, buffer_igk}, 0));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    et.add("Launch the Kernel");
    OCL_CHECK(err, err = q.enqueueTask(krnl_vector_add));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    et.add("Copy Result from Device Global Memory to Host Local Memory");
    OCL_CHECK(err, err = q.enqueueMigrateMemObjects({buffer_data}, CL_MIGRATE_MEM_OBJECT_HOST));
    OCL_CHECK(err, err = q.finish());
    et.finish();

    et.add("Compare the results of the Device to the simulation");
    for (int i = 0; i < DATA_SIZE; ++i) output_data[i] = input_data[i];
    int match = 0;
    for (int i = 0; i < DATA_SIZE; i++) {
        if (output_data[i] != sw_result[i]) {
            std::cout << "Error: Result mismatch" << std::endl;
            std::cout << "i = " << i << " CPU result = " << sw_result[i]
                      << " Device result = " << input_data[i] << std::endl;
            match = 1;
            break;
        }
    }
    et.finish();

    std::cout <<"----------------- Key execution times -----------------" << std::endl;
    et.print();
    std::cout << "TEST " << (match ? "FAILED" : "PASSED") << std::endl;
    return (match ? EXIT_FAILURE : EXIT_SUCCESS);
}
