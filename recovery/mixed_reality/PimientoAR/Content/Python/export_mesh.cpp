#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <iomanip>
#include <iostream>
#include <string>

static std::string json_string(const std::string& value) {
    std::string out = "\"";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out += '\\';
        if (c >= 32) out += static_cast<char>(c);
    }
    return out + "\"";
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: export_mesh source.fbx\n";
        return 2;
    }
    Assimp::Importer importer;
    const aiScene* scene = importer.ReadFile(argv[1], aiProcess_Triangulate |
        aiProcess_JoinIdenticalVertices | aiProcess_PreTransformVertices |
        aiProcess_GenSmoothNormals | aiProcess_ImproveCacheLocality);
    if (!scene || !scene->HasMeshes()) {
        std::cerr << importer.GetErrorString() << '\n';
        return 1;
    }

    std::cout << std::setprecision(9) << "{\"vertices\":[";
    bool first = true;
    unsigned int vertex_offset = 0;
    for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
        const aiMesh* mesh = scene->mMeshes[m];
        for (unsigned int v = 0; v < mesh->mNumVertices; ++v) {
            if (!first) std::cout << ',';
            first = false;
            const aiVector3D& p = mesh->mVertices[v];
            std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ']';
        }
        vertex_offset += mesh->mNumVertices;
    }
    std::cout << "],\"faces\":[";
    first = true;
    vertex_offset = 0;
    for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
        const aiMesh* mesh = scene->mMeshes[m];
        for (unsigned int f = 0; f < mesh->mNumFaces; ++f) {
            const aiFace& face = mesh->mFaces[f];
            if (face.mNumIndices != 3) continue;
            if (!first) std::cout << ',';
            first = false;
            std::cout << '[' << face.mIndices[0] + vertex_offset << ','
                      << face.mIndices[1] + vertex_offset << ','
                      << face.mIndices[2] + vertex_offset << ',' << mesh->mMaterialIndex << ']';
        }
        vertex_offset += mesh->mNumVertices;
    }
    std::cout << "],\"materials\":[";
    for (unsigned int i = 0; i < scene->mNumMaterials; ++i) {
        if (i) std::cout << ',';
        const aiMaterial* material = scene->mMaterials[i];
        aiString name("material");
        material->Get(AI_MATKEY_NAME, name);
        aiColor4D diffuse(0.5f, 0.5f, 0.5f, 1.0f);
        material->Get(AI_MATKEY_COLOR_DIFFUSE, diffuse);
        std::cout << "{\"name\":" << json_string(name.C_Str()) << ",\"diffuse\":["
                  << diffuse.r << ',' << diffuse.g << ',' << diffuse.b << "]}";
    }
    std::cout << "]}\n";
    return 0;
}
